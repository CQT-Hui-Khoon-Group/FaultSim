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
/// - StochasticStabilizer channel with persisted nonnegative stabilizer mixtures
/// - Mixture channel with recursively composed weighted child channels
/// - Composition channel with ordered relative-infidelity child channels
/// - Channel parameter parsing and validation
/// - Channel-specific mathematical properties
///
/// The tests check parsing, Kraus/PTM construction, distribution generation, and selected
/// numerical properties through the public channel APIs. Shared-index probes additionally
/// verify byte-based freshness, local overrides, concurrent reuse, and malformed records.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <test_paths.hpp>
#include <Simulation/Noise/Channel/Depolarizing.hpp>
#include <Simulation/Noise/Channel/AmplitudeDamping.hpp>
#include <Simulation/Noise/Channel/Channel.hpp>
#include <Simulation/Noise/Channel/Unitary.hpp>
#include <Simulation/Noise/Channel/Nonunitary.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithFixedRatios.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithDilutedUnitaryKraus.hpp>
#include <Simulation/Noise/Channel/NonunitaryWithUnitaryKraus.hpp>
#include <Simulation/Noise/Channel/StochasticStabilizer.hpp>
#include <Simulation/Noise/Channel/Mixture.hpp>
#include <Simulation/Noise/Channel/Composition.hpp>
#include <Simulation/Noise/Channel/PauliTwirling.hpp>
#include <Simulation/Noise/Channel/ChannelBase.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <exception>
#include <execution>
#include <numeric>
#include <complex>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <cmath>

namespace {

////////////////////////////////////////////////////////////
/// @brief RAII resource-directory redirection with fixture-directory cleanup.
////////////////////////////////////////////////////////////
class ScopedResourcesPath {
 public:
    ////////////////////////////////////////////////////////////
    /// @brief Save the resource root and select this scope's test directory, clearing its existing contents.
    ///
    /// @param resourcesPath Isolated resource directory used by the fixture.
    ////////////////////////////////////////////////////////////
    explicit ScopedResourcesPath(
        std::filesystem::path resourcesPath)
        : priorResourcesPath(RESOURCES_PATH),
          resourcesPath(std::move(resourcesPath)) {
        std::error_code ec;
        std::filesystem::remove_all(this->resourcesPath, ec);
        std::filesystem::create_directories(this->resourcesPath);
        RESOURCES_PATH = this->resourcesPath;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restore the saved resource root and remove this scope's fixture directory.
    ////////////////////////////////////////////////////////////
    ~ScopedResourcesPath() {
        RESOURCES_PATH = priorResourcesPath;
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
};

////////////////////////////////////////////////////////////
/// @brief Exposes per-instance membership and shared snapshot identity without changing channel calculations.
////////////////////////////////////////////////////////////
class ChannelCacheProbe : public Depolarizing {
public:
    ////////////////////////////////////////////////////////////
    /// @brief Construct the fixed depolarizing channel under the active test resource root.
    ////////////////////////////////////////////////////////////
    ChannelCacheProbe() : Depolarizing("X:1|Y:1|Z:1", {1e-4, 1e-2, 2}) {}
    ////////////////////////////////////////////////////////////
    /// @brief Expose payload-index identifiers for fixture assertions.
    ////////////////////////////////////////////////////////////
    using ChannelBase::CacheIndex;
    ////////////////////////////////////////////////////////////
    /// @brief Expose membership queries for fixture assertions.
    /// @copydetails ChannelBase::HasCachedIndex
    ////////////////////////////////////////////////////////////
    using ChannelBase::HasCachedIndex;
    ////////////////////////////////////////////////////////////
    /// @brief Expose local membership overrides for isolation checks.
    /// @copydetails ChannelBase::SetCachedIndex
    ////////////////////////////////////////////////////////////
    using ChannelBase::SetCachedIndex;
    ////////////////////////////////////////////////////////////
    /// @brief Expose instance-local clearing for invalidation checks.
    ////////////////////////////////////////////////////////////
    using ChannelBase::ClearCacheIndexes;
    ////////////////////////////////////////////////////////////
    /// @brief Return the shared snapshot's identity without transferring ownership.
    /// @return Snapshot address, or null before an index snapshot has been loaded.
    ////////////////////////////////////////////////////////////
    const void* SnapshotIdentity() const { return sharedCacheIndexes.get(); }
    ////////////////////////////////////////////////////////////
    /// @brief Override a persisted strength without writing it to disk.
    /// @param infidelity Canonical infidelity identifying the entry.
    /// @param strength One-qubit strength used only by this instance.
    ////////////////////////////////////////////////////////////
    void SetLocalStrength(double infidelity, double strength) {
        cachedChannelStrengths[1][QuantizeDouble(infidelity)] = strength;
    }
};

////////////////////////////////////////////////////////////
/// @brief Append one native binary membership or strength record to an isolated fixture.
/// @param path Index file to append.
/// @param numQubits Serialized channel arity.
/// @param infidelity Canonical channel infidelity.
/// @param strength Optional third field for a strength-index record.
////////////////////////////////////////////////////////////
void AppendChannelIndexRecord(const std::filesystem::path& path, std::uint64_t numQubits,
                              double infidelity, std::optional<double> strength = std::nullopt) {
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file.write(reinterpret_cast<const char*>(&numQubits), sizeof(numQubits));
    file.write(reinterpret_cast<const char*>(&infidelity), sizeof(infidelity));
    if (strength) file.write(reinterpret_cast<const char*>(&*strength), sizeof(*strength));
    if (!file) throw std::runtime_error("Unable to write test channel index.");
}

////////////////////////////////////////////////////////////
/// @brief Identical files share parsed indexes while local additions, suppression, copying, and clearing stay isolated.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, ReusesIndexesAndIsolatesOverrides) {
    ScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_indexes");
    ChannelCacheProbe seed;
    const auto directory = GetChannelDir() / seed.GetChannelIdentifier(true);
    const std::array<const char*, 4> files = {
        "kraus_cache.bin", "ptm_cache.bin", "quasi_dist_cache.bin", "sampling_dist_cache.bin"};
    for (const auto* file : files) {
        AppendChannelIndexRecord(directory / file, 1, 0.01);
        AppendChannelIndexRecord(directory / file, 2, 0.02);
    }
    ChannelCacheProbe first, second;
    ASSERT_NE(first.SnapshotIdentity(), nullptr);
    EXPECT_EQ(first.SnapshotIdentity(), second.SnapshotIdentity());
    for (const auto index : {ChannelCacheProbe::CacheIndex::Kraus, ChannelCacheProbe::CacheIndex::PTM,
                            ChannelCacheProbe::CacheIndex::QuasiDistribution, ChannelCacheProbe::CacheIndex::SamplingDistribution}) {
        EXPECT_TRUE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
        EXPECT_TRUE(first.HasCachedIndex(index, 2, QuantizeDouble(0.02)));
        first.SetCachedIndex(index, 1, QuantizeDouble(0.01), false);
        first.SetCachedIndex(index, 1, QuantizeDouble(0.03), true);
        EXPECT_FALSE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
        EXPECT_TRUE(second.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
        EXPECT_FALSE(second.HasCachedIndex(index, 1, QuantizeDouble(0.03)));
        ChannelCacheProbe copy(first);
        copy.SetCachedIndex(index, 1, QuantizeDouble(0.01), true);
        EXPECT_FALSE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
    }
    first.ClearCacheIndexes();
    EXPECT_EQ(first.SnapshotIdentity(), nullptr);
    EXPECT_FALSE(first.HasCachedIndex(ChannelCacheProbe::CacheIndex::Kraus, 1, QuantizeDouble(0.03)));
    EXPECT_TRUE(second.HasCachedIndex(ChannelCacheProbe::CacheIndex::Kraus, 1, QuantizeDouble(0.01)));
}

////////////////////////////////////////////////////////////
/// @brief Concurrent constructors share a snapshot and expose the same persisted membership.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, ReusesSnapshotAcrossConcurrentConstructors) {
    ScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_concurrent");
    ChannelCacheProbe seed;
    AppendChannelIndexRecord(GetChannelDir() / seed.GetChannelIdentifier(true) / "ptm_cache.bin", 1, 0.01);
    std::array<std::shared_ptr<ChannelCacheProbe>, 16> probes;
    std::array<std::exception_ptr, 16> errors;
    std::array<std::size_t, 16> indices;
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    // Construction acquires the channel-index mutex, so unsequenced execution is unsafe.
    std::for_each(std::execution::par, indices.begin(), indices.end(), [&](std::size_t index) {
        try {
            probes[index] = std::make_shared<ChannelCacheProbe>();
        } catch (...) {
            errors[index] = std::current_exception();
        }
    });
    for (std::size_t index = 0; index < probes.size(); ++index) {
        ASSERT_FALSE(errors[index]);
        ASSERT_NE(probes[index], nullptr);
        EXPECT_EQ(probes[index]->SnapshotIdentity(), probes[0]->SnapshotIdentity());
        EXPECT_TRUE(probes[index]->HasCachedIndex(ChannelCacheProbe::CacheIndex::PTM, 1, QuantizeDouble(0.01)));
    }
}

////////////////////////////////////////////////////////////
/// @brief Exact bytes detect same-size, same-timestamp replacements, appends, and deletion while live snapshots stay stable.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, DetectsContentChangesWithoutRelyingOnTimestamps) {
    ScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_freshness");
    ChannelCacheProbe seed;
    const auto path = GetChannelDir() / seed.GetChannelIdentifier(true) / "quasi_dist_cache.bin";
    AppendChannelIndexRecord(path, 1, 0.01);
    ChannelCacheProbe original;
    const auto timestamp = std::filesystem::last_write_time(path);
    const auto size = std::filesystem::file_size(path);
    std::filesystem::remove(path);
    AppendChannelIndexRecord(path, 1, 0.02);
    std::filesystem::last_write_time(path, timestamp);
    ASSERT_EQ(std::filesystem::file_size(path), size);
    ChannelCacheProbe replacement;
    EXPECT_NE(original.SnapshotIdentity(), replacement.SnapshotIdentity());
    const auto index = ChannelCacheProbe::CacheIndex::QuasiDistribution;
    EXPECT_TRUE(original.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
    EXPECT_FALSE(replacement.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
    EXPECT_TRUE(replacement.HasCachedIndex(index, 1, QuantizeDouble(0.02)));
    AppendChannelIndexRecord(path, 1, 0.03);
    ChannelCacheProbe appended;
    EXPECT_TRUE(appended.HasCachedIndex(index, 1, QuantizeDouble(0.03)));
    std::filesystem::remove(path);
    ChannelCacheProbe deleted;
    EXPECT_FALSE(deleted.HasCachedIndex(index, 1, QuantizeDouble(0.02)));
    EXPECT_TRUE(appended.HasCachedIndex(index, 1, QuantizeDouble(0.02)));
}

////////////////////////////////////////////////////////////
/// @brief Persisted duplicate strengths retain last-record wins; local unsaved strengths and ordinary writes remain visible correctly.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, PreservesStrengthPrecedenceAndWrites) {
    ScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_strengths");
    ChannelCacheProbe seed;
    const auto path = GetChannelDir() / seed.GetChannelIdentifier(true) / "channel_strength_cache.bin";
    AppendChannelIndexRecord(path, 1, 0.02, 0.1);
    AppendChannelIndexRecord(path, 1, 0.02, 0.2);
    ChannelCacheProbe first, second;
    EXPECT_DOUBLE_EQ(first.GetStrength(0.02, 1), 0.2);
    first.SetLocalStrength(0.02, 0.3);
    EXPECT_DOUBLE_EQ(first.GetStrength(0.02, 1), 0.3);
    EXPECT_DOUBLE_EQ(second.GetStrength(0.02, 1), 0.2);
    const double computed = first.GetStrength(0.01, 1);
    ChannelCacheProbe afterWrite;
    EXPECT_NE(first.SnapshotIdentity(), afterWrite.SnapshotIdentity());
    EXPECT_DOUBLE_EQ(afterWrite.GetStrength(0.01, 1), computed);
    EXPECT_DOUBLE_EQ(afterWrite.GetStrength(0.02, 1), 0.2);
    first.ClearCacheIndexes();
    EXPECT_EQ(first.SnapshotIdentity(), nullptr);
}

////////////////////////////////////////////////////////////
/// @brief A persisted index with a missing payload regenerates the distribution and restores local availability.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, RegeneratesMissingIndexedPayload) {
    ScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_payload_recovery");
    ChannelCacheProbe seed;
    const auto directory = GetChannelDir() / seed.GetChannelIdentifier(true);
    AppendChannelIndexRecord(directory / "quasi_dist_cache.bin", 1, 0.01);
    ChannelCacheProbe first, second;
    const auto snapshot = first.SnapshotIdentity();
    const auto index = ChannelCacheProbe::CacheIndex::QuasiDistribution;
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
    EXPECT_NEAR(total, 1.0, 1e-12);
    EXPECT_TRUE(first.HasCachedIndex(index, 1, QuantizeDouble(0.01)));
    EXPECT_EQ(first.SnapshotIdentity(), snapshot);
    EXPECT_EQ(second.GetQuasiDistribution(0.01, 1), distribution);
    EXPECT_TRUE(std::filesystem::exists(directory / "QuasiDistributions" /
        ("1q_" + std::to_string(QuantizeDouble(0.01)) + ".bin")));
}

////////////////////////////////////////////////////////////
/// @brief Switching roots prevents reuse across directories, even when both index files have identical bytes.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, SeparatesResourceRoots) {
    ScopedResourcesPath outer(GetTestResourcesPath() / "shared_channel_root_a");
    ChannelCacheProbe seed;
    AppendChannelIndexRecord(GetChannelDir() / seed.GetChannelIdentifier(true) / "ptm_cache.bin", 1, 0.01);
    ChannelCacheProbe first;
    {
        ScopedResourcesPath inner(GetTestResourcesPath() / "shared_channel_root_b");
        ChannelCacheProbe otherSeed;
        AppendChannelIndexRecord(GetChannelDir() / otherSeed.GetChannelIdentifier(true) / "ptm_cache.bin", 1, 0.01);
        ChannelCacheProbe second;
        EXPECT_NE(first.SnapshotIdentity(), second.SnapshotIdentity());
        EXPECT_TRUE(second.HasCachedIndex(ChannelCacheProbe::CacheIndex::PTM, 1, QuantizeDouble(0.01)));
    }
    EXPECT_TRUE(first.HasCachedIndex(ChannelCacheProbe::CacheIndex::PTM, 1, QuantizeDouble(0.01)));
}

////////////////////////////////////////////////////////////
/// @brief Incomplete membership tails are ignored; malformed strengths throw and cannot poison later reuse.
////////////////////////////////////////////////////////////
TEST(ChannelCacheSnapshotTest, HandlesIncompleteRecordsWithoutPublishingInvalidStrengths) {
    ScopedResourcesPath resources(GetTestResourcesPath() / "shared_channel_truncation");
    ChannelCacheProbe seed;
    const auto directory = GetChannelDir() / seed.GetChannelIdentifier(true);
    AppendChannelIndexRecord(directory / "kraus_cache.bin", 1, 0.01);
    {
        std::ofstream file(directory / "kraus_cache.bin", std::ios::binary | std::ios::app);
        file.put('x');
    }
    ChannelCacheProbe membership;
    EXPECT_TRUE(membership.HasCachedIndex(ChannelCacheProbe::CacheIndex::Kraus, 1, QuantizeDouble(0.01)));
    AppendChannelIndexRecord(directory / "channel_strength_cache.bin", 1, 0.01);
    EXPECT_THROW(ChannelCacheProbe{}, std::runtime_error);
    std::filesystem::remove(directory / "channel_strength_cache.bin");
    ChannelCacheProbe recovered;
    EXPECT_EQ(membership.SnapshotIdentity(), recovered.SnapshotIdentity());
}

////////////////////////////////////////////////////////////
/// @brief Read native size_t label-length, label-byte, and double-weight records until end of a trusted ratio fixture.
///
/// @param filePath Fixture file path.
/// @return Label-to-weight map from the binary file.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> ReadNonidentityRatios(
    const std::filesystem::path& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open ratio file: " + filePath.string());
    }

    std::unordered_map<std::string, double> ratios;
    file.seekg(0, std::ios::end);
    const std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    std::streamsize bytesRead = 0;
    while (bytesRead < fileSize) {
        std::size_t keyLength = 0;
        file.read(reinterpret_cast<char*>(&keyLength), sizeof(keyLength));
        bytesRead += sizeof(keyLength);

        std::string key(keyLength, '\0');
        file.read(key.data(), static_cast<std::streamsize>(keyLength));
        bytesRead += static_cast<std::streamsize>(keyLength);

        double value = 0.0;
        file.read(reinterpret_cast<char*>(&value), sizeof(value));
        bytesRead += sizeof(value);

        ratios.emplace(std::move(key), value);
    }
    return ratios;
}

////////////////////////////////////////////////////////////
/// @brief Read pairs of native size_t-length-prefixed strings until end of a trusted correlated-label fixture.
///
/// @param filePath Fixture file path.
/// @return Mapping from each stored key to its correlated operation label.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, std::string> ReadTwoQubitCorrelatedLabels(
    const std::filesystem::path& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open correlated-label file: " + filePath.string());
    }

    std::unordered_map<std::string, std::string> labels;
    file.seekg(0, std::ios::end);
    const std::streamsize fileSize = file.tellg();
    file.seekg(0, std::ios::beg);

    std::streamsize bytesRead = 0;
    while (bytesRead < fileSize) {
        std::size_t keyLength = 0;
        file.read(reinterpret_cast<char*>(&keyLength), sizeof(keyLength));
        bytesRead += sizeof(keyLength);

        std::string key(keyLength, '\0');
        file.read(key.data(), static_cast<std::streamsize>(keyLength));
        bytesRead += static_cast<std::streamsize>(keyLength);

        std::size_t valueLength = 0;
        file.read(reinterpret_cast<char*>(&valueLength), sizeof(valueLength));
        bytesRead += sizeof(valueLength);

        std::string value(valueLength, '\0');
        file.read(value.data(), static_cast<std::streamsize>(valueLength));
        bytesRead += static_cast<std::streamsize>(valueLength);

        labels.emplace(std::move(key), std::move(value));
    }
    return labels;
}

////////////////////////////////////////////////////////////
/// @brief Read a binary fixture without interpreting its contents.
///
/// @param filePath Fixture file path.
/// @return File bytes; throws when opening or determining the size fails.
////////////////////////////////////////////////////////////
std::vector<char> ReadBinaryFile(
    const std::filesystem::path& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open binary file: " + filePath.string());
    }
    file.seekg(0, std::ios::end);
    const std::streamsize fileSize = file.tellg();
    if (fileSize < 0) {
        throw std::runtime_error("Failed to determine binary file size: " + filePath.string());
    }
    file.seekg(0, std::ios::beg);
    const std::size_t byteCount = static_cast<std::size_t>(fileSize);
    std::vector<char> bytes(byteCount);
    file.read(bytes.data(), fileSize);
    return bytes;
}

////////////////////////////////////////////////////////////
/// @brief Overwrite a host-binary distribution fixture using a size_t count, sized labels, and double weights.
///
/// @param filePath Fixture file path.
/// @param distribution Operation labels mapped to signed weights.
////////////////////////////////////////////////////////////
void WriteDistributionFile(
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
/// @brief Sign counts and signed/negative mass of a coefficient map.
////////////////////////////////////////////////////////////
struct RatioSummary {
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
/// @brief Accumulate signed mass and counts of positive and negative coefficients.
///
/// @param ratios Operation labels mapped to signed coefficients.
/// @return Coefficient sum, positive/negative counts, and absolute negative mass.
////////////////////////////////////////////////////////////
RatioSummary SummarizeRatios(
    const std::unordered_map<std::string, double>& ratios) {
    RatioSummary summary;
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
/// @brief Generate fixed ratios in an isolated resource directory and read the resulting cache.
///
/// @param channelArgs Parameterized channel arguments.
/// @param resourcesPath Isolated resource directory used by the fixture.
/// @return Newly generated nonidentity coefficient map.
////////////////////////////////////////////////////////////
std::unordered_map<std::string, double> GenerateFreshFixedRatios(
    const std::string& channelArgs,
    const std::filesystem::path& resourcesPath) {
    ScopedResourcesPath scopedResources(resourcesPath);
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 3};
    NonunitaryWithFixedRatios channel(channelArgs, noiseRange);
    const std::filesystem::path ratioFile =
        GetChannelDir() / channel.GetChannelIdentifier(true) / "NonidentityRatios.bin";
    return ReadNonidentityRatios(ratioFile);
}

////////////////////////////////////////////////////////////
/// @brief Counted I/X channel exposing direct stable-region construction for cache tests.
////////////////////////////////////////////////////////////
class StableDistributionConstructionProbe : public ChannelBase {
 public:
    ////////////////////////////////////////////////////////////
    /// @brief Construct a counted one-qubit channel for stable-region cache tests.
    ////////////////////////////////////////////////////////////
    StableDistributionConstructionProbe()
        : ChannelBase(
              "StableDistributionConstructionProbe",
              {1e-8, 1e-1, 33}) {}

    ////////////////////////////////////////////////////////////
    /// @brief Copy this probe through its base-class ownership interface.
    ///
    /// @return Independent heap-allocated copy of the probe.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> Clone() const override {
        return std::make_unique<StableDistributionConstructionProbe>(*this);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Count a generation call and construct a one-qubit I/X mixture.
    ///
    /// @param channelStrength Channel's internal strength parameter.
    /// @param numQubits Number of qubits in the test register.
    /// @return Identity and X Kraus matrices.
    ////////////////////////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override {
        if (numQubits != 1) {
            throw std::invalid_argument(
                "StableDistributionConstructionProbe supports one qubit.");
        }
        ++generationCount;
        return {
            std::sqrt(1.0 - channelStrength) * I,
            std::sqrt(channelStrength) * X};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Use the target infidelity directly as this probe's one-qubit channel strength.
    ///
    /// @param targetInfidelity Target channel infidelity.
    /// @param numQubits Number of qubits in the test register.
    /// @return Unchanged target; rejects other arities.
    ////////////////////////////////////////////////////////////
    double ComputeChannelStrengthAtTargetInfidelity(
        double targetInfidelity,
        std::size_t numQubits) const override {
        if (numQubits != 1) {
            throw std::invalid_argument(
                "StableDistributionConstructionProbe supports one qubit.");
        }
        return targetInfidelity;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Call the base stable-region constructor for this one-qubit probe.
    ///
    /// @return Constructed stable distribution regions.
    ////////////////////////////////////////////////////////////
    std::vector<StableChannelDistributionRegion>
    ConstructStableRegions() const {
        return ConstructStableChannelDistributionRegions(1);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Reset the probe's Kraus-generation call counter.
    ////////////////////////////////////////////////////////////
    void ResetGenerationCount() const {
        generationCount = 0;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Read the probe's Kraus-generation call counter.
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

}  // namespace

///////////////////////////////////////////
/// @brief Test fixture for channel implementation tests
///
/// This fixture provides a controlled testing environment with:
/// - Standardized test parameters and ranges
/// - Helper functions for channel validation
/// Channel caches persist under the configured resource root. Random-channel
/// indices identify cached data, not deterministic generator seeds; standalone
/// tests use ScopedResourcesPath when they need freshly generated resources.
///////////////////////////////////////////
class ChannelImplementationsTest : public ::testing::Test {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
        // Create test noise range
        testNoiseRange = {0.001, 0.1, 10};
        
        // Create test channels with different parameters
        CreateTestChannels();
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared cleanup.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
        // Clean up any test resources
    }
    
    ///////////////////////////////////////////
    /// @brief Creates standardized test channels for validation
    ///
    /// This method generates various test channels including:
    /// - Depolarizing channels with different parameter configurations
    /// - Amplitude damping channels
    /// - Unitary channels with different rotation axes
    /// - Nonunitary channels with different parameters
    ///////////////////////////////////////////
    void CreateTestChannels() {
        // Depolarizing channels with different parameter configurations
        balancedDepolarizing = std::make_unique<Depolarizing>("X:1|Y:1|Z:1", testNoiseRange);
        unbalancedDepolarizing = std::make_unique<Depolarizing>("X:2|Y:1|Z:1", testNoiseRange);
        xOnlyDepolarizing = std::make_unique<Depolarizing>("X:1", testNoiseRange);
        yOnlyDepolarizing = std::make_unique<Depolarizing>("Y:1", testNoiseRange);
        zOnlyDepolarizing = std::make_unique<Depolarizing>("Z:1", testNoiseRange);
        defaultDepolarizing = std::make_unique<Depolarizing>("", testNoiseRange);
        
        // Amplitude damping channel
        amplitudeDamping = std::make_unique<AmplitudeDamping>("", testNoiseRange);
        
        // Unitary channels with explicit Pauli rotation axes.
        xRotation = std::make_unique<Unitary>("X", testNoiseRange);
        yRotation = std::make_unique<Unitary>("Y", testNoiseRange);
        zRotation = std::make_unique<Unitary>("Z", testNoiseRange);
        
        // Nonunitary channels with different parameters (using integer identifiers)
        nonunitary2 = std::make_unique<Nonunitary>("2|0", testNoiseRange);
        nonunitary5 = std::make_unique<Nonunitary>("5|1", testNoiseRange);
        
        // NonunitaryWithFixedRatios channels (using integer identifiers)
        fixedRatios10 = std::make_unique<NonunitaryWithFixedRatios>("10|0", testNoiseRange);
        fixedRatios3 = std::make_unique<NonunitaryWithFixedRatios>("3|1", testNoiseRange);
    }
    
    // Test channels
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
    
    // Test parameters
    ////////////////////////////////////////////////////////////
    /// @brief Minimum physical metric, maximum physical metric, and grid resolution.
    ////////////////////////////////////////////////////////////
    std::tuple<double, double, std::size_t> testNoiseRange;
    
    ////////////////////////////////////////////////////////////
    /// @brief Compare matrices using Eigen's isApprox tolerance.
    ///
    /// @param A First matrix.
    /// @param B Second matrix.
    /// @param tolerance Comparison tolerance.
    /// @return True when Eigen reports approximate equality.
    ////////////////////////////////////////////////////////////
    bool MatricesApproximatelyEqual(const Eigen::MatrixXcd& A, const Eigen::MatrixXcd& B, double tolerance = 1e-10) {
        return A.isApprox(B, tolerance);
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Compare matrices using Eigen's isApprox tolerance.
    ///
    /// @param A First matrix.
    /// @param B Second matrix.
    /// @param tolerance Comparison tolerance.
    /// @return True when Eigen reports approximate equality.
    ////////////////////////////////////////////////////////////
    bool MatricesApproximatelyEqual(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B, double tolerance = 1e-10) {
        return A.isApprox(B, tolerance);
    }
    
    ////////////////////////////////////////////////////////////
    /// @brief Compare equally sized ordered Kraus lists using Eigen's isApprox tolerance.
    ///
    /// @param A First ordered Kraus list.
    /// @param B Second ordered Kraus list.
    /// @param tolerance Comparison tolerance.
    /// @return True when list sizes and every corresponding matrix match.
    ////////////////////////////////////////////////////////////
    bool KrausOperatorsApproximatelyEqual(const std::vector<Eigen::MatrixXcd>& A, const std::vector<Eigen::MatrixXcd>& B, double tolerance = 1e-10) {
        if (A.size() != B.size()) return false;
        for (std::size_t i = 0; i < A.size(); ++i) {
            if (!A[i].isApprox(B[i], tolerance)) return false;
        }
        return true;
    }

    ///////////////////////////////////////////
    /// @brief Computes @f$\sum_i K_i^\dagger K_i@f$ for a Kraus list (identity for trace-preserving maps).
    ///
    /// @param krausOperators Kraus operators whose conjugate products are summed.
    /// @return Matrix sum @f$\sum_i K_i^\dagger K_i@f$; empty matrix for an empty input list.
    ///////////////////////////////////////////
    Eigen::MatrixXcd SumKrausConjugateProducts(
        const std::vector<Eigen::MatrixXcd>& krausOperators) const {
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

    ///////////////////////////////////////////
    /// @brief Verifies CPTP trace-preservation completeness @f$\sum_i K_i^\dagger K_i = I@f$.
    ///
    /// @param krausOperators Kraus operators checked for trace preservation.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Eigen isApprox comparison tolerance.
    ///////////////////////////////////////////
    void ExpectKrausCompletenessIdentity(
        const std::vector<Eigen::MatrixXcd>& krausOperators,
        const std::string& contextLabel,
        double tolerance) const {
        ASSERT_FALSE(krausOperators.empty()) << contextLabel << ": Kraus list is empty";
        const int dim = krausOperators[0].rows();
        const Eigen::MatrixXcd id = Eigen::MatrixXcd::Identity(dim, dim);
        const Eigen::MatrixXcd sum = SumKrausConjugateProducts(krausOperators);
        EXPECT_TRUE(sum.isApprox(id, tolerance))
            << contextLabel << ": expected sum_i K_i^dag K_i = I_dim, ||sum - I||_max = "
            << (sum - id).cwiseAbs().maxCoeff();
    }

    ///////////////////////////////////////////
    /// @brief Verifies the codebase PTM convention for trace-preserving maps: row 0 is \(e_0^T\) (identity Pauli coefficient preserved).
    ///
    /// @param channelPtm Pauli transfer matrix checked for the trace-preserving first-row convention.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Eigen isApprox row-comparison tolerance.
    ///////////////////////////////////////////
    void ExpectTracePreservingPtmFirstRow(
        const Eigen::MatrixXd& channelPtm,
        const std::string& contextLabel,
        double tolerance) const {
        Eigen::RowVectorXd expected = Eigen::RowVectorXd::Zero(channelPtm.cols());
        expected(0) = 1.0;
        EXPECT_TRUE(channelPtm.row(0).isApprox(expected, tolerance))
            << contextLabel << ": TP map PTM first row should be [1,0,...,0]; row0 = " << channelPtm.row(0);
    }

    ///////////////////////////////////////////
    /// @brief Verifies `GetPauliTransferMatrix` matches `ComputePauliTransferMatrix` on the same Kraus list.
    ///
    /// @param channelPtm PTM returned by the channel implementation.
    /// @param krausOperators Kraus operators used to recompute the reference PTM.
    /// @param contextLabel Label included in assertion output.
    /// @param tolerance Eigen isApprox comparison tolerance.
    ///////////////////////////////////////////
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

    ///////////////////////////////////////////
    /// @brief Runs completeness, TP first row, and PTM–Kraus consistency for one channel / qubit count.
    ///
    /// @param channel Channel implementation queried for Kraus operators and PTMs.
    /// @param caseLabel Label included in assertion output.
    /// @param channelInfidelity Channel infidelity passed to the channel.
    /// @param numQubits Channel arity passed to the channel.
    /// @param krausTol Tolerance for Kraus trace-preservation checks.
    /// @param ptmTol Tolerance for PTM first-row checks.
    /// @param matchTol Tolerance for PTM-vs-Kraus consistency checks.
    ///////////////////////////////////////////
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

    ///////////////////////////////////////////
    /// @brief Reference single-qubit amplitude-damping Kraus operators at strength @p gamma.
    ///
    /// @param gamma Damping probability in `[0, 1]`.
    /// @return Reference Kraus operators for one-qubit amplitude damping.
    ///////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildReferenceSingleQubitAmplitudeDampingKraus(double gamma) const {
        if (gamma < 0.0 || gamma > 1.0) {
            throw std::invalid_argument(
                "BuildReferenceSingleQubitAmplitudeDampingKraus: gamma must be in [0, 1].");
        }
        const double noJumpExcitedAmplitude = std::sqrt(1.0 - gamma);
        const double jumpAmplitude = std::sqrt(gamma);
        const Eigen::MatrixXcd K0 = PROJ_00 + noJumpExcitedAmplitude * (I - PROJ_00);
        const Eigen::MatrixXcd K1 = jumpAmplitude * LOWER_01;
        return {K0, K1};
    }

    ///////////////////////////////////////////
    /// @brief Reference @f$E_\gamma \otimes E_{a\gamma}@f$ Kraus operators (qubit 1 then qubit 2).
    ///
    /// @param gamma Base damping probability for the first qubit.
    /// @param modifier Multiplier applied to @p gamma for the second qubit.
    /// @return Tensor-product two-qubit amplitude-damping Kraus operators.
    ///////////////////////////////////////////
    std::vector<Eigen::MatrixXcd> BuildReferenceTensorTwoQubitAmplitudeDampingKraus(
        double gamma,
        double modifier) const {
        const auto firstQubitKraus = BuildReferenceSingleQubitAmplitudeDampingKraus(gamma);
        const auto secondQubitKraus =
            BuildReferenceSingleQubitAmplitudeDampingKraus(modifier * gamma);
        std::vector<Eigen::MatrixXcd> krausOperators;
        krausOperators.reserve(firstQubitKraus.size() * secondQubitKraus.size());
        for (const auto& firstKraus : firstQubitKraus) {
            for (const auto& secondKraus : secondQubitKraus) {
                krausOperators.emplace_back(
                    Eigen::kroneckerProduct(firstKraus, secondKraus).eval());
            }
        }
        return krausOperators;
    }

    ///////////////////////////////////////////
    /// @brief Returns true when two Kraus sets induce the same channel (PTM match).
    ///
    /// @param krausA First Kraus set.
    /// @param krausB Second Kraus set.
    /// @param tolerance Eigen isApprox PTM-comparison tolerance.
    /// @return True if both non-empty Kraus sets produce approximately equal PTMs.
    ///////////////////////////////////////////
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

    ///////////////////////////////////////////
    /// @brief Reference general two-qubit amplitude-damping Kraus construction for nonnegative rates.
    ///
    /// @param gamma Base damping probability applied to each listed transition rate.
    /// @param rate01to00 Relative rate for @f$|01\rangle \to |00\rangle@f$.
    /// @param rate10to00 Relative rate for @f$|10\rangle \to |00\rangle@f$.
    /// @param rate11to10 Relative rate for @f$|11\rangle \to |10\rangle@f$.
    /// @param rate11to01 Relative rate for @f$|11\rangle \to |01\rangle@f$.
    /// @param rate11to00 Relative rate for @f$|11\rangle \to |00\rangle@f$.
    /// @return Reference Kraus operators for the configured two-qubit damping process.
    ///////////////////////////////////////////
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
        const double probability11Total =
            probability11to10 + probability11to01 + probability11to00;

        if (probability01to00 > 1.0 || probability10to00 > 1.0 || probability11Total > 1.0) {
            throw std::invalid_argument(
                "BuildReferenceGeneralTwoQubitAmplitudeDampingKraus: "
                "channel strength violates CPTP bounds for the specified rates.");
        }

        std::vector<Eigen::MatrixXcd> krausOperators;
        krausOperators.reserve(6);

        krausOperators.push_back(
            PROJ_00_2Q +
            std::sqrt(1.0 - probability01to00) * PROJ_01_2Q +
            std::sqrt(1.0 - probability10to00) * PROJ_10_2Q +
            std::sqrt(1.0 - probability11Total) * PROJ_11_2Q);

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
/// @brief Channel fixture variant that skips eager construction of the shared channel corpus.
////////////////////////////////////////////////////////////
class ChannelImplementationsStandaloneTest : public ChannelImplementationsTest {
protected:
    ////////////////////////////////////////////////////////////
    /// @brief No-op fixture hook; this fixture needs no shared setup.
    ////////////////////////////////////////////////////////////
    void SetUp() override {}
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
    double PureStateInfidelity(
        const std::vector<Eigen::MatrixXcd>& krausOperators,
        const Eigen::VectorXcd& state) const {
        double survivalProbability = 0.0;
        for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
            survivalProbability += std::norm(
                (state.adjoint() * krausOperator * state)(0, 0));
        }
        return std::clamp(1.0 - survivalProbability, 0.0, 1.0);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Refines a candidate state by deterministic complex coordinate ascent.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @param state Nonzero initial amplitude vector, normalized locally before refinement.
    /// @return Largest infidelity found by the local search, not a certified global maximum.
    ////////////////////////////////////////////////////////////
    double RefinePureStateInfidelity(
        const std::vector<Eigen::MatrixXcd>& krausOperators,
        Eigen::VectorXcd state) const {
        state.normalize();
        double bestInfidelity = PureStateInfidelity(krausOperators, state);
        double step = 0.25;
        for (std::size_t refinement = 0; refinement < 24; ++refinement) {
            bool improved = false;
            for (Eigen::Index component = 0;
                 component < state.size();
                 ++component) {
                for (const std::complex<double> direction :
                     {std::complex<double>(1.0, 0.0),
                      std::complex<double>(0.0, 1.0)}) {
                    for (const double sign : {-1.0, 1.0}) {
                        Eigen::VectorXcd candidate = state;
                        candidate(component) += sign * step * direction;
                        if (candidate.norm() <= 1e-14) {
                            continue;
                        }
                        candidate.normalize();
                        const double candidateInfidelity =
                            PureStateInfidelity(krausOperators, candidate);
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
    /// @brief Independently searches the Bloch sphere for one-qubit WRST infidelity.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @return Largest infidelity found by the grid search and local refinement.
    ////////////////////////////////////////////////////////////
    double IndependentOneQubitWrst(
        const std::vector<Eigen::MatrixXcd>& krausOperators) const {
        double bestInfidelity = 0.0;
        Eigen::VectorXcd bestState(2);
        bestState << 1.0, 0.0;
        constexpr std::size_t polarResolution = 80;
        constexpr std::size_t azimuthalResolution = 160;
        for (std::size_t polarIndex = 0;
             polarIndex <= polarResolution;
             ++polarIndex) {
            const double polarAngle =
                M_PI * static_cast<double>(polarIndex) /
                static_cast<double>(polarResolution);
            for (std::size_t azimuthalIndex = 0;
                 azimuthalIndex < azimuthalResolution;
                 ++azimuthalIndex) {
                const double azimuthalAngle =
                    2.0 * M_PI *
                    static_cast<double>(azimuthalIndex) /
                    static_cast<double>(azimuthalResolution);
                Eigen::VectorXcd state(2);
                state <<
                    std::cos(polarAngle / 2.0),
                    std::exp(std::complex<double>(0.0, azimuthalAngle)) *
                        std::sin(polarAngle / 2.0);
                const double infidelity =
                    PureStateInfidelity(krausOperators, state);
                if (infidelity > bestInfidelity) {
                    bestInfidelity = infidelity;
                    bestState = state;
                }
            }
        }
        return std::max(
            bestInfidelity,
            RefinePureStateInfidelity(krausOperators, bestState));
    }

    ////////////////////////////////////////////////////////////
    /// @brief Independently performs deterministic multistart optimization for two-qubit WRST infidelity.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @return Largest infidelity found over the seeded starts and local refinements.
    ////////////////////////////////////////////////////////////
    double IndependentTwoQubitWrst(
        const std::vector<Eigen::MatrixXcd>& krausOperators) const {
        std::vector<Eigen::VectorXcd> starts;
        for (Eigen::Index basisIndex = 0; basisIndex < 4; ++basisIndex) {
            Eigen::VectorXcd state = Eigen::VectorXcd::Zero(4);
            state(basisIndex) = 1.0;
            starts.push_back(state);
        }

        const double inverseSqrtTwo = 1.0 / std::sqrt(2.0);
        for (const std::pair<Eigen::Index, Eigen::Index>& pair :
             {std::pair<Eigen::Index, Eigen::Index>{0, 3},
              {1, 2}}) {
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

        std::mt19937 generator(190734U);
        std::normal_distribution<double> normalDistribution(0.0, 1.0);
        for (std::size_t sample = 0; sample < 96; ++sample) {
            Eigen::VectorXcd state(4);
            for (Eigen::Index component = 0;
                 component < state.size();
                 ++component) {
                state(component) = std::complex<double>(
                    normalDistribution(generator),
                    normalDistribution(generator));
            }
            state.normalize();
            starts.push_back(state);
        }

        double bestInfidelity = 0.0;
        for (const Eigen::VectorXcd& start : starts) {
            bestInfidelity = std::max(
                bestInfidelity,
                RefinePureStateInfidelity(krausOperators, start));
        }
        return bestInfidelity;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Independently evaluates exact average channel infidelity from Kraus traces.
    ///
    /// @param krausOperators Ordered Kraus matrices.
    /// @return Kraus-trace average infidelity, clamped to [0, 1].
    ////////////////////////////////////////////////////////////
    double IndependentAverageInfidelity(
        const std::vector<Eigen::MatrixXcd>& krausOperators) const {
        const double dimension =
            static_cast<double>(krausOperators.front().rows());
        double traceNormSum = 0.0;
        for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
            traceNormSum += std::norm(krausOperator.trace());
        }
        return std::clamp(
            1.0 -
                (dimension + traceNormSum) /
                    (dimension * (dimension + 1.0)),
            0.0,
            1.0);
    }
};

///////////////////////////////////////////
/// @brief Test for depolarizing channel parameter parsing
///
/// This test checks that depolarizing channel parameters are parsed correctly
/// from various input formats.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingParameterParsing) {
    // Test balanced depolarizing channel
    auto balancedRatios = Depolarizing::ParsePauliRatios("X:1|Y:1|Z:1");
    EXPECT_EQ(balancedRatios["X"], 1) << "X ratio should be 1 for balanced channel";
    EXPECT_EQ(balancedRatios["Y"], 1) << "Y ratio should be 1 for balanced channel";
    EXPECT_EQ(balancedRatios["Z"], 1) << "Z ratio should be 1 for balanced channel";
    
    // Test unbalanced depolarizing channel
    auto unbalancedRatios = Depolarizing::ParsePauliRatios("X:2|Y:1|Z:1");
    EXPECT_EQ(unbalancedRatios["X"], 2) << "X ratio should be 2 for unbalanced channel";
    EXPECT_EQ(unbalancedRatios["Y"], 1) << "Y ratio should be 1 for unbalanced channel";
    EXPECT_EQ(unbalancedRatios["Z"], 1) << "Z ratio should be 1 for unbalanced channel";
    
    // Test single parameter channel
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

///////////////////////////////////////////
/// @brief Test for depolarizing channel argument normalization
///
/// This test checks that depolarizing channel arguments are normalized correctly
/// to check consistent channel identification.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingArgumentNormalization) {
    // Test normalization of balanced channel
    auto normalized1 = Depolarizing::NormalizeArgumentFormat("X:1|Y:1|Z:1");
    EXPECT_EQ(normalized1, "X:1|Y:1|Z:1") << "Already normalized arguments should remain unchanged";
    
    // Test normalization with different ordering
    auto normalized2 = Depolarizing::NormalizeArgumentFormat("Z:1|X:1|Y:1");
    EXPECT_EQ(normalized2, "X:1|Y:1|Z:1") << "Arguments should be normalized to standard order";
    
    // Test normalization with extra whitespace
    auto normalized3 = Depolarizing::NormalizeArgumentFormat(" X:1 | Y:1 | Z:1 ");
    EXPECT_EQ(normalized3, "X:1|Y:1|Z:1") << "Whitespace should be removed";
    
    // Test default arguments for an empty input.
    auto normalized4 = Depolarizing::NormalizeArgumentFormat("");
    EXPECT_EQ(normalized4, "X:1|Y:1|Z:1") << "Commas should be converted to pipes";
    
    // Test normalization of single parameter
    auto normalized5 = Depolarizing::NormalizeArgumentFormat("X:1");
    EXPECT_EQ(normalized5, "X:1") << "Single parameter should be normalized correctly";
}

///////////////////////////////////////////
/// @brief Test for depolarizing channel Kraus operator generation
///
/// This test checks that depolarizing channels generate correct Kraus operators
/// for different parameter configurations.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, DepolarizingKrausOperatorGeneration) {
    double testInfidelity = 0.1;
    int numQubits = 1;
    
    // Test balanced depolarizing channel
    auto balancedKraus = balancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
    auto testStrength = balancedDepolarizing->GetStrength(testInfidelity, numQubits);
    EXPECT_EQ(balancedKraus.size(), 4) << "Balanced depolarizing should have 4 Kraus operators";
    
    // Check that the first operator is the identity component
    EXPECT_TRUE(MatricesApproximatelyEqual(balancedKraus[0], std::sqrt(1 - testStrength) * I, 1e-4)) 
        << "First Kraus operator should be identity component";
    
    // Check that the other operators are Pauli components
    EXPECT_TRUE(MatricesApproximatelyEqual(balancedKraus[1], std::sqrt(testStrength/3) * X, 1e-4)) 
        << "Second Kraus operator should be X component";
    EXPECT_TRUE(MatricesApproximatelyEqual(balancedKraus[2], std::sqrt(testStrength/3) * Y, 1e-4)) 
        << "Third Kraus operator should be Y component";
    EXPECT_TRUE(MatricesApproximatelyEqual(balancedKraus[3], std::sqrt(testStrength/3) * Z, 1e-4)) 
        << "Fourth Kraus operator should be Z component";
    
    // Test unbalanced depolarizing channel
    auto unbalancedKraus = unbalancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
    testStrength = unbalancedDepolarizing->GetStrength(testInfidelity, numQubits);
    EXPECT_EQ(unbalancedKraus.size(), 4) << "Unbalanced depolarizing should have 4 Kraus operators";
    
    // Check that the X component has different weight
    double totalWeight = 2 + 1 + 1; // X:2, Y:1, Z:1
    EXPECT_TRUE(MatricesApproximatelyEqual(unbalancedKraus[1], std::sqrt(2*testStrength/totalWeight) * X, 1e-4)) 
        << "X component should have correct weight for unbalanced channel";
    
    // Test X-only depolarizing channel
    auto xOnlyKraus = xOnlyDepolarizing->GetKrausOperators(testInfidelity, numQubits);
    testStrength = xOnlyDepolarizing->GetStrength(testInfidelity, numQubits);
    EXPECT_EQ(xOnlyKraus.size(), 2) << "X-only depolarizing should have 2 Kraus operators";
    
    // Check that only X component is present
    EXPECT_TRUE(MatricesApproximatelyEqual(xOnlyKraus[0], std::sqrt(1 - testStrength) * I, 1e-4)) 
        << "First Kraus operator should be identity component";
    EXPECT_TRUE(MatricesApproximatelyEqual(xOnlyKraus[1], std::sqrt(testStrength) * X, 1e-4)) 
        << "Second Kraus operator should be X component";
}

///////////////////////////////////////////
/// @brief Test for amplitude damping channel
///
/// This test checks that amplitude damping channels match expected behavior
/// and generate appropriate Kraus operators.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingChannel) {
    double testInfidelity = 0.1;
    int numQubits = 1;
    
    // Test amplitude damping channel Kraus operators
    auto krausOps = amplitudeDamping->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_EQ(krausOps.size(), 2) << "Amplitude damping should have 2 Kraus operators";
    
    // Check the no-jump attenuation operator, which is not proportional to identity.
    auto testStrength = amplitudeDamping->GetStrength(testInfidelity, numQubits);
    Eigen::MatrixXcd expectedE0 = (Eigen::MatrixXcd(2, 2) << 1, 0, 0, std::sqrt(1-testStrength)).finished();
    EXPECT_TRUE(MatricesApproximatelyEqual(krausOps[0], expectedE0, 1e-4)) 
        << "First Kraus operator should be identity component";
    
    // Check that the second operator is the damping component
    Eigen::MatrixXcd expectedE1 = (Eigen::MatrixXcd(2, 2) << 0, std::sqrt(testStrength), 0, 0).finished();
    EXPECT_TRUE(MatricesApproximatelyEqual(krausOps[1], expectedE1, 1e-4)) 
        << "Second Kraus operator should be damping component";
    
    // Test that channel preserves trace
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
    auto result = ApplyChannel(krausOps, testState);
    EXPECT_NEAR(result.trace().real(), 1.0, 1e-10) << "Amplitude damping should preserve trace";
}

///////////////////////////////////////////
/// @brief Normalization and identifier strings for parameterized amplitude damping.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingArgumentNormalization) {
    EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat(""), "");
    EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2"), "2");
    EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2.0"), "2");
    EXPECT_EQ(AmplitudeDamping::NormalizeArgumentFormat("2|4|2|4|2"), "0.5|1|0.5|1|0.5");

    EXPECT_EQ(
        Channel::ConstructChannelIdentifier("AmplitudeDamping(2|4|2|4|2)"),
        "AmplitudeDamping(0.5|1|0.5|1|0.5)");
    EXPECT_EQ(
        Channel::ConstructChannelIdentifier("AmplitudeDamping(2)"),
        "AmplitudeDamping(2)");
}

///////////////////////////////////////////
/// @brief Distinct cache identifiers for each amplitude-damping argument mode.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Two-qubit tensor modifier @f$E_\gamma \otimes E_{2\gamma}@f$ matches reference Kraus/PTM.
///////////////////////////////////////////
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
    ExpectKrausCompletenessIdentity(kraus, "AmplitudeDamping tensor modifier", 1e-10);
    EXPECT_TRUE(KrausSetsInduceSameChannel(kraus, referenceKraus, 1e-10))
        << "Tensor-modifier Kraus should match E_gamma (x) E_{2*gamma}";

    const auto symmetricKraus = symmetricChannel.GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(KrausSetsInduceSameChannel(kraus, symmetricKraus, 1e-8))
        << "Tensor modifier channel should differ from symmetric E_gamma (x) E_gamma";

    ExpectValidKrausAndPtmRepresentations(
        tensorChannel,
        "AmplitudeDamping tensor modifier",
        testInfidelity,
        numQubits,
        1e-10,
        1e-10,
        1e-10);
}

////////////////////////////////////////////////////////////
/// @brief Verify two qubit amplitude damping tensor average distribution reconstructs ptm.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, TwoQubitAmplitudeDampingTensorAverageDistributionReconstructsPtm) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimAmplitudeDampingTensorAverageDistribution");
    AmplitudeDamping channel("2", {1e-5, 1e-3, 3});
    constexpr double targetAverageInfidelity = 7.499e-4;
    const double resolvedWrstInfidelity =
        channel.ResolveChannelInfidelity(
            targetAverageInfidelity,
            2,
            "ChannelInfidelity(AVG)");
    const Eigen::MatrixXd channelPTM =
        channel.GetPauliTransferMatrix(
            resolvedWrstInfidelity,
            2);
    const auto distribution =
        channel.GetQuasiDistribution(
            resolvedWrstInfidelity,
            2);
    const auto& stabilizerPTMs =
        GetStabilizerChannelPTMs(2);

    Eigen::MatrixXd reconstructedPTM =
        Eigen::MatrixXd::Zero(16, 16);
    double weightSum = 0.0;
    for (const auto& [label, weight] : distribution) {
        ASSERT_TRUE(stabilizerPTMs.contains(label));
        reconstructedPTM += weight * stabilizerPTMs.at(label);
        weightSum += weight;
    }

    EXPECT_NEAR(weightSum, 1.0, 1e-8);
    EXPECT_TRUE(
        channelPTM.isApprox(
            reconstructedPTM,
            1e-8));

    const std::filesystem::path stableCachePath =
        GetChannelDir() /
        channel.GetChannelIdentifier(true) /
        "StableDistributionRegions" /
        "2q.bin";
    ASSERT_TRUE(std::filesystem::exists(stableCachePath));

    const auto& stableRegions =
        channel.GetStableChannelDistributionRegions(2);
    ASSERT_GT(stableRegions.size(), 1u);
    for (const double infidelity : {1e-5, 1e-3}) {
        const std::int64_t lane =
            QuantizeDouble(infidelity);
        const auto regionIt = std::find_if(
            stableRegions.begin(),
            stableRegions.end(),
            [lane](const StableChannelDistributionRegion& region) {
              return lane >= region.minimumChannelInfidelityLane &&
                  lane < region.maximumChannelInfidelityLaneExclusive;
            });
        ASSERT_NE(regionIt, stableRegions.end());
        const auto distribution =
            channel.GetQuasiDistribution(infidelity, 2);
        ASSERT_EQ(
            distribution.size(),
            regionIt->referenceDistribution.size());
        Eigen::MatrixXd targetReconstructedPTM =
            Eigen::MatrixXd::Zero(16, 16);
        double targetWeightSum = 0.0;
        for (const auto& [label, weight] : distribution) {
            EXPECT_TRUE(
                regionIt->referenceDistribution.contains(label));
            EXPECT_TRUE(std::isfinite(weight));
            targetReconstructedPTM +=
                weight * stabilizerPTMs.at(label);
            targetWeightSum += weight;
        }
        EXPECT_NEAR(targetWeightSum, 1.0, 1e-8);
        EXPECT_TRUE(
            channel.GetPauliTransferMatrix(
                infidelity,
                2)
                .isApprox(
                    targetReconstructedPTM,
                    1e-8));
    }

    AmplitudeDamping freshChannel("2", {1e-5, 1e-3, 3});
    EXPECT_EQ(
        freshChannel.GetQuasiDistribution(1e-3, 2),
        channel.GetQuasiDistribution(1e-3, 2));
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit damping/rotation mixtures retain validated references through support expansion and reload.
/// @details Uses isolated resources to exercise construction even on a warm test run.
///          Checks reference support, normalization, and reconstruction; verifies
///          region reload equality and target reconstruction across nearby weak-noise strengths.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, TwoQubitMixtureStableReferencesReconstructAndReload) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimTwoQubitMixtureStableReferences");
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
                EXPECT_GE(std::abs(weight / gamma), 1e-12);
                reconstructedResidual += (weight / gamma) * basis.at(label);
            }
        }
        const auto target = channel.GetPauliTransferMatrix(
            RepresentativeDouble(region.referenceChannelInfidelityLane), 2);
        const Eigen::MatrixXd targetResidual = (target - distribution.at("I") * basis.at("I")) / gamma;
        EXPECT_NEAR(weightSum, 1.0, 1e-10);
        EXPECT_LE((reconstructedResidual - targetResidual).norm() / std::max(1.0, targetResidual.norm()), 1e-7);
    }

    Mixture reloaded("1|AmplitudeDamping|1|Unitary(Z)", noiseRange);
    const auto& reloadedRegions = reloaded.GetStableChannelDistributionRegions(2);
    ASSERT_EQ(reloadedRegions.size(), regions.size());
    for (std::size_t index = 0; index < regions.size(); ++index) {
        EXPECT_EQ(reloadedRegions[index].minimumChannelInfidelityLane, regions[index].minimumChannelInfidelityLane);
        EXPECT_EQ(reloadedRegions[index].maximumChannelInfidelityLaneExclusive, regions[index].maximumChannelInfidelityLaneExclusive);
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
        EXPECT_LE((reloaded.GetPauliTransferMatrix(infidelity, 2) - reconstructed).norm(), 1e-8);
    }
}

////////////////////////////////////////////////////////////
/// @brief Verify stable generic distribution cache regenerates invalid files.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, StableGenericDistributionCacheRegeneratesInvalidFiles) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimStableGenericDistributionCache");
    const std::tuple<double, double, std::size_t> noiseRange = {1e-8, 1e-1, 33};
    AmplitudeDamping channel("", noiseRange);

    const auto stableDistribution =
        channel.GetQuasiDistribution(1e-3, 1);
    const std::filesystem::path stableCachePath =
        GetChannelDir() /
        channel.GetChannelIdentifier(true) /
        "StableDistributionRegions" /
        "1q.bin";
    ASSERT_TRUE(std::filesystem::exists(stableCachePath));
    const auto initialWriteTime =
        std::filesystem::last_write_time(stableCachePath);
    EXPECT_EQ(
        channel.GetQuasiDistribution(1e-3, 1),
        stableDistribution);
    EXPECT_EQ(
        std::filesystem::last_write_time(stableCachePath),
        initialWriteTime);

    AmplitudeDamping loadedChannel("", noiseRange);
    EXPECT_EQ(
        loadedChannel.GetQuasiDistribution(1e-3, 1),
        stableDistribution);

    {
        std::ofstream truncatedFile(
            stableCachePath,
            std::ios::binary |
                std::ios::trunc);
        truncatedFile.write("bad", 3);
    }
    AmplitudeDamping truncatedChannel("", noiseRange);
    EXPECT_EQ(
        truncatedChannel.GetQuasiDistribution(1e-3, 1),
        stableDistribution);

    WriteDistributionFile(
        stableCachePath,
        {{"I", std::numeric_limits<double>::quiet_NaN()}});
    AmplitudeDamping nonfiniteChannel("", noiseRange);
    EXPECT_EQ(
        nonfiniteChannel.GetQuasiDistribution(1e-3, 1),
        stableDistribution);

    WriteDistributionFile(
        stableCachePath,
        {{"I", 1.0}});
    AmplitudeDamping invalidReconstructionChannel("", noiseRange);
    EXPECT_EQ(
        invalidReconstructionChannel.GetQuasiDistribution(1e-3, 1),
        stableDistribution);
}

////////////////////////////////////////////////////////////
/// @brief Verify direct stable construction ignores channel representation caches.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, DirectStableConstructionIgnoresChannelRepresentationCaches) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimDirectStableDistributionConstruction");
    StableDistributionConstructionProbe channel;

    std::vector<double> infidelities =
        GenerateRange(1e-8, 1e-1, 33, true);
    infidelities.push_back(1e-3);
    for (const double infidelity : infidelities) {
        channel.GetPauliTransferMatrix(infidelity, 1);
    }

    channel.ResetGenerationCount();
    const auto stableRegions = channel.ConstructStableRegions();

    EXPECT_GT(channel.GenerationCount(), 0u);
    ASSERT_FALSE(stableRegions.empty());
    EXPECT_TRUE(
        stableRegions.front()
            .referenceDistribution
            .contains("I"));
    EXPECT_FALSE(
        std::filesystem::exists(
            GetChannelDir() /
            channel.GetChannelIdentifier(true) /
            "StableDistributionRegions" /
            "1q.bin"));
}

///////////////////////////////////////////
/// @brief Constructed stable regions satisfy runtime continuation and preserve reference labels.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, ConstructedStableRegionsSatisfyRuntimeContinuation) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimStableRegionRuntimeContinuation");
    StableDistributionConstructionProbe channel;
    const auto stableRegions = channel.ConstructStableRegions();
    const auto& stabilizerPTMs = GetStabilizerChannelPTMs(1);

    ASSERT_FALSE(stableRegions.empty());
    for (const double infidelity : GenerateRange(1e-8, 1e-1, 65, true)) {
        const std::int64_t infidelityLane = QuantizeDouble(infidelity);
        const auto regionIt = std::find_if(
            stableRegions.begin(),
            stableRegions.end(),
            [infidelityLane](const StableChannelDistributionRegion& region) {
                return infidelityLane >= region.minimumChannelInfidelityLane &&
                    infidelityLane < region.maximumChannelInfidelityLaneExclusive;
            });
        ASSERT_NE(regionIt, stableRegions.end());

        const auto distribution = CalculateRestrictedChannelDistribution(
            channel.GetPauliTransferMatrix(infidelity, 1),
            infidelity,
            regionIt->referenceDistribution,
            stabilizerPTMs);
        ASSERT_EQ(distribution.size(), regionIt->referenceDistribution.size());
        for (const auto& [label, coefficient] : regionIt->referenceDistribution) {
            (void)coefficient;
            EXPECT_TRUE(distribution.contains(label));
        }
    }
}

///////////////////////////////////////////
/// @brief General five-rate two-qubit amplitude damping: CPTP, PTM, and |11> population decay.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingGeneralRatesTwoQubit) {
    const double testInfidelity = 0.04;
    const std::size_t numQubits = 2;

    AmplitudeDamping generalChannel("1|1|1|1|1", testNoiseRange);
    const double gamma = generalChannel.GetStrength(testInfidelity, numQubits);
    ASSERT_GE(gamma, 0.0);
    ASSERT_LE(gamma, 1.0);

    const auto kraus = generalChannel.GetKrausOperators(testInfidelity, numQubits);
    const auto referenceKraus = BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(
        gamma, 1.0, 1.0, 1.0, 1.0, 1.0);
    ASSERT_EQ(kraus.size(), 6u) << "General two-qubit channel has K0 plus five jump operators";
    ASSERT_EQ(referenceKraus.size(), kraus.size());
    ExpectKrausCompletenessIdentity(kraus, "AmplitudeDamping general rates", 1e-10);
    EXPECT_TRUE(KrausSetsInduceSameChannel(kraus, referenceKraus, 1e-10))
        << "General-rate Kraus should match reference construction at optimized gamma";

    Eigen::MatrixXcd rho11 = Eigen::MatrixXcd::Zero(4, 4);
    rho11(3, 3) = 1.0;
    const Eigen::MatrixXcd evolved = ApplyChannel(kraus, rho11);
    const double expectedSurvival = 1.0 - 3.0 * gamma;
    EXPECT_NEAR(evolved(3, 3).real(), expectedSurvival, 1e-10)
        << "|11> survival should be 1 - gamma*(r_11->10 + r_11->01 + r_11->00)";
    EXPECT_NEAR(evolved(2, 2).real(), gamma, 1e-10) << "|10> population from |11>->|10>";
    EXPECT_NEAR(evolved(1, 1).real(), gamma, 1e-10) << "|01> population from |11>->|01>";
    EXPECT_NEAR(evolved(0, 0).real(), gamma, 1e-10) << "|00> population from |11>->|00>";
    EXPECT_NEAR(evolved.trace().real(), 1.0, 1e-10);

    ExpectValidKrausAndPtmRepresentations(
        generalChannel,
        "AmplitudeDamping general rates",
        testInfidelity,
        numQubits,
        1e-10,
        1e-10,
        1e-10);
}

///////////////////////////////////////////
/// @brief Single-qubit Kraus are unchanged for parameterized two-qubit argument modes.
///////////////////////////////////////////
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
    EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, tensorKraus, 1e-12));
    EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, generalKraus, 1e-12));
}

///////////////////////////////////////////
/// @brief Invalid amplitude-damping argument strings and CPTP bounds are rejected.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingInvalidArguments) {
    EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("1|2|3"), std::invalid_argument);
    EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("-1"), std::invalid_argument);
    EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("0|0|0|0|0"), std::invalid_argument);
    EXPECT_THROW(AmplitudeDamping::NormalizeArgumentFormat("not_a_number"), std::invalid_argument);

    EXPECT_THROW(
        BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(0.4, 1.0, 1.0, 1.0, 1.0, 1.0),
        std::invalid_argument)
        << "Three |11> jumps at gamma=0.4 with unit rates violate CPTP (sum > 1)";

    EXPECT_NO_THROW(
        BuildReferenceGeneralTwoQubitAmplitudeDampingKraus(0.3, 1.0, 1.0, 1.0, 1.0, 1.0))
        << "Three |11> jumps at gamma=0.3 with unit rates remain CPTP";

    EXPECT_THROW(
        BuildReferenceSingleQubitAmplitudeDampingKraus(1.01),
        std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Two-qubit amplitude-damping parameterizations produce distinct channels.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingQubitCountBehavior) {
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
    EXPECT_FALSE(KrausSetsInduceSameChannel(defaultTwoQubitKraus, tensorTwoQubitKraus, 1e-8))
        << "Default symmetric 2q AD should differ from tensor-modifier 2q AD";
    EXPECT_FALSE(KrausSetsInduceSameChannel(defaultTwoQubitKraus, generalTwoQubitKraus, 1e-8))
        << "Default symmetric 2q AD should differ from general-rate 2q AD";
}

///////////////////////////////////////////
/// @brief Canonicalization for two-qubit-only channel parameters.
///////////////////////////////////////////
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
    EXPECT_EQ(
        Nonunitary::NormalizeArgumentFormat("2|0|2|1|4"),
        "2|0|2|1|4");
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

///////////////////////////////////////////
/// @brief Channel factory wiring for parameterized amplitude damping.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, AmplitudeDampingChannelFactoryWiring) {
    const double testInfidelity = 0.03;
    const std::size_t numQubits = 2;

    Channel tensorWrapped("AmplitudeDamping(2)", testNoiseRange);
    AmplitudeDamping tensorDirect("2", testNoiseRange);

    const auto wrappedKraus = tensorWrapped().GetKrausOperators(testInfidelity, numQubits);
    const auto directKraus = tensorDirect.GetKrausOperators(testInfidelity, numQubits);

    EXPECT_EQ(tensorWrapped().GetChannelIdentifier(), tensorDirect.GetChannelIdentifier());
    EXPECT_TRUE(KrausSetsInduceSameChannel(wrappedKraus, directKraus, 1e-12));
}

///////////////////////////////////////////
/// @brief PauliTwirling canonicalizes the wrapped channel through the inner channel normalizer.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingArgumentNormalization) {
    EXPECT_EQ(
        PauliTwirling::NormalizeArgumentFormat(" AmplitudeDamping(2|4|2|4|2) "),
        "AmplitudeDamping(0.5|1|0.5|1|0.5)");
    EXPECT_EQ(
        Channel::ConstructChannelIdentifier("PauliTwirling(AmplitudeDamping(2))"),
        "PauliTwirling(AmplitudeDamping(2))");
    EXPECT_THROW(PauliTwirling::NormalizeArgumentFormat("   "), std::invalid_argument);
}

///////////////////////////////////////////
/// @brief PauliTwirling quasi-distribution matches the closed-form single-qubit AD twirl.
///////////////////////////////////////////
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
        EXPECT_NEAR(distribution.at(label), expectedProbability, 1e-10);
        probabilitySum += distribution.at(label);
    }
    EXPECT_NEAR(probabilitySum, 1.0, 1e-12);
}

///////////////////////////////////////////
/// @brief PauliTwirling Kraus operators are Pauli operators scaled by square-root probabilities.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, PauliTwirlingKrausAndInheritedPtmArePauliDiagonal) {
    const double testInfidelity = 0.04;
    const std::size_t numQubits = 1;

    Channel twirledChannel("PauliTwirling(AmplitudeDamping)", testNoiseRange);
    const auto distribution = twirledChannel().GetQuasiDistribution(testInfidelity, numQubits);
    const auto krausOperators = twirledChannel().GetKrausOperators(testInfidelity, numQubits);

    ASSERT_EQ(krausOperators.size(), distribution.size());
    ExpectKrausCompletenessIdentity(krausOperators, "PauliTwirling(AmplitudeDamping)", 1e-10);

    const auto paulis = GetPauliOperators(numQubits);
    for (const auto& kraus : krausOperators) {
        bool matchedPauli = false;
        for (const auto& [label, probability] : distribution) {
            if (probability <= PAULI_TWIRLING_ZERO_TOLERANCE) {
                continue;
            }
            const Eigen::MatrixXcd expectedKraus = std::sqrt(probability) * paulis.at(label);
            matchedPauli = matchedPauli || kraus.isApprox(expectedKraus, 1e-10);
        }
        EXPECT_TRUE(matchedPauli) << "Each twirled Kraus operator should equal sqrt(p_P) P";
    }

    const auto ptm = twirledChannel().GetPauliTransferMatrix(testInfidelity, numQubits);
    EXPECT_TRUE(ptm.isApprox(ComputePauliTransferMatrix(krausOperators), 1e-12));
    for (Eigen::Index row = 0; row < ptm.rows(); ++row) {
        for (Eigen::Index col = 0; col < ptm.cols(); ++col) {
            if (row != col) {
                EXPECT_NEAR(ptm(row, col), 0.0, 1e-12);
            }
        }
    }

    const auto& samplingDistribution = twirledChannel().GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_EQ(samplingDistribution, distribution);
}

///////////////////////////////////////////
/// @brief PauliTwirling preserves average infidelity for a raw strength.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Test for unitary channel with different rotation axes
///
/// This test checks that unitary channels match expected behavior
/// for different rotation axes.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, UnitaryChannelRotations) {
    double testStrength = 0.1;
    int numQubits = 1;
    
    // Test X rotation
    auto xKraus = xRotation->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(xKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";
    
    // Check that the operator is unitary
    auto xOperator = xKraus[0];
    auto xProduct = xOperator * xOperator.adjoint();
    EXPECT_TRUE(MatricesApproximatelyEqual(xProduct, I)) << "X rotation operator should be unitary";
    
    // Test Y rotation
    auto yKraus = yRotation->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(yKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";
    
    auto yOperator = yKraus[0];
    auto yProduct = yOperator * yOperator.adjoint();
    EXPECT_TRUE(MatricesApproximatelyEqual(yProduct, I)) << "Y rotation operator should be unitary";
    
    // Test Z rotation
    auto zKraus = zRotation->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(zKraus.size(), 1) << "Unitary channel should have 1 Kraus operator";
    
    auto zOperator = zKraus[0];
    auto zProduct = zOperator * zOperator.adjoint();
    EXPECT_TRUE(MatricesApproximatelyEqual(zProduct, I)) << "Z rotation operator should be unitary";
    
    // Test that all operators are different
    EXPECT_FALSE(MatricesApproximatelyEqual(xOperator, yOperator)) 
        << "X and Y rotation operators should be different";
    EXPECT_FALSE(MatricesApproximatelyEqual(xOperator, zOperator)) 
        << "X and Z rotation operators should be different";
    EXPECT_FALSE(MatricesApproximatelyEqual(yOperator, zOperator)) 
        << "Y and Z rotation operators should be different";
}

///////////////////////////////////////////
/// @brief Unitary two-qubit defaults use the direct A tensor A generator.
///////////////////////////////////////////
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
    EXPECT_TRUE(MatricesApproximatelyEqual(kraus.front(), expected, 1e-8))
        << "Unitary(Z) should default to exp[-i theta/2 Z tensor Z]";
}

////////////////////////////////////////////////////////////
/// @brief Verify a freshly generated indexed unitary reuses valid one- and two-qubit stable-region caches.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, RandomUnitaryTwoQubitCacheIndexPassesDecompositionValidation) {
    const std::string testSeed = "92006";
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        ("FaultSimRandomUnitaryTwoQubitValidation_" + testSeed));
    const std::tuple<double, double, std::size_t> noiseRange = {1e-9, 1e-1, 9};
    Unitary randomUnitary(testSeed, noiseRange);

    EXPECT_NO_THROW(
        randomUnitary.GetKrausOperators(1e-3, 2));

    const std::filesystem::path stableDistributionDirectory =
        GetChannelDir() /
        randomUnitary.GetChannelIdentifier(true) /
        "StableDistributionRegions";
    const std::filesystem::path oneQubitStableDistributionFile =
        stableDistributionDirectory / "1q.bin";
    const std::filesystem::path twoQubitStableDistributionFile =
        stableDistributionDirectory / "2q.bin";
    ASSERT_TRUE(std::filesystem::exists(oneQubitStableDistributionFile));
    ASSERT_TRUE(std::filesystem::exists(twoQubitStableDistributionFile));

    const auto oneQubitDistribution =
        randomUnitary.GetQuasiDistribution(1e-3, 1);
    const auto twoQubitDistribution =
        randomUnitary.GetQuasiDistribution(1e-3, 2);
    const auto oneQubitWriteTime =
        std::filesystem::last_write_time(oneQubitStableDistributionFile);
    const auto twoQubitWriteTime =
        std::filesystem::last_write_time(twoQubitStableDistributionFile);

    const std::filesystem::path channelDirectory =
        GetChannelDir() /
        randomUnitary.GetChannelIdentifier(true);
    std::filesystem::remove_all(
        channelDirectory /
        "QuasiDistributions");
    std::filesystem::remove(
        channelDirectory /
        "quasi_dist_cache.bin");

    Unitary loadedRandomUnitary(testSeed, noiseRange);
    EXPECT_EQ(
        loadedRandomUnitary.GetQuasiDistribution(1e-3, 1),
        oneQubitDistribution);
    EXPECT_EQ(
        loadedRandomUnitary.GetQuasiDistribution(1e-3, 2),
        twoQubitDistribution);
    EXPECT_EQ(
        std::filesystem::last_write_time(oneQubitStableDistributionFile),
        oneQubitWriteTime);
    EXPECT_EQ(
        std::filesystem::last_write_time(twoQubitStableDistributionFile),
        twoQubitWriteTime);
}

///////////////////////////////////////////
/// @brief Weighted unitary two-qubit arguments normalize into the requested generator.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitWeightedGenerator) {
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    const double testInfidelity = 0.02;
    const std::size_t numQubits = 2;
    Unitary zRotation("Z|1|2|3", noiseRange);

    const double strength = zRotation.GetStrength(testInfidelity, numQubits);
    const auto kraus = zRotation.GetKrausOperators(testInfidelity, numQubits);
    ASSERT_EQ(kraus.size(), 1u);

    const Eigen::MatrixXcd generator =
        (1.0 / 6.0) * Eigen::kroneckerProduct(Z, I).eval() +
        (2.0 / 6.0) * Eigen::kroneckerProduct(I, Z).eval() +
        (3.0 / 6.0) * Eigen::kroneckerProduct(Z, Z).eval();
    const Eigen::MatrixXcd expected =
        (-std::complex<double>(0, strength) * generator / 2.0).exp();
    EXPECT_TRUE(MatricesApproximatelyEqual(kraus.front(), expected, 1e-8));
}

///////////////////////////////////////////
/// @brief Unitary two-qubit parameters leave the single-qubit channel unchanged.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryOneQubitIgnoresTwoQubitWeights) {
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    const double testInfidelity = 0.02;
    Unitary defaultZ("Z", noiseRange);
    Unitary weightedZ("Z|1|2|3", noiseRange);

    const auto defaultKraus = defaultZ.GetKrausOperators(testInfidelity, 1);
    const auto weightedKraus = weightedZ.GetKrausOperators(testInfidelity, 1);
    ASSERT_EQ(defaultKraus.size(), 1u);
    ASSERT_EQ(weightedKraus.size(), 1u);
    EXPECT_TRUE(KrausSetsInduceSameChannel(defaultKraus, weightedKraus, 1e-12));
}

///////////////////////////////////////////
/// @brief Two-qubit unitary generators remain Hermitian with spectral norm one.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitGeneratorIsHermitianAndSpectralNormOne) {
    const std::filesystem::path resourcesPath =
        std::filesystem::temp_directory_path() / "faultsim_unitary_two_qubit_generator_norm_test";
    ScopedResourcesPath scopedResources(resourcesPath);

    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    ////////////////////////////////////////////////////////////
    /// @brief Input parameters and expected results for one table-driven case.
    ////////////////////////////////////////////////////////////
    struct Case {
        ////////////////////////////////////////////////////////////
        /// @brief Unitary channel arguments specifying the generator and its weights.
        ////////////////////////////////////////////////////////////
        std::string args;
        ////////////////////////////////////////////////////////////
        /// @brief Single-qubit Pauli matrix defining the generator axis; not owned.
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
        ASSERT_TRUE(sigma.isApprox(sigma.adjoint(), 1e-14))
            << testCase.args << ": single-qubit axis must be Hermitian";
        const double sigmaFrobeniusPerDim =
            std::sqrt((sigma.adjoint() * sigma).trace().real() / 2.0);
        EXPECT_NEAR(sigmaFrobeniusPerDim, 1.0, 1e-14)
            << testCase.args << ": single-qubit axis should have normalized Frobenius norm one";

        const Eigen::MatrixXcd generator =
            testCase.aiWeight * Eigen::kroneckerProduct(sigma, I).eval() +
            testCase.iaWeight * Eigen::kroneckerProduct(I, sigma).eval() +
            testCase.aaWeight * Eigen::kroneckerProduct(sigma, sigma).eval();

        EXPECT_TRUE(generator.isApprox(generator.adjoint(), 1e-14))
            << testCase.args << ": two-qubit generator must be Hermitian";

        const double generatorFrobeniusPerDim =
            std::sqrt((generator.adjoint() * generator).trace().real() / 4.0);
        const double expectedFrobeniusPerDim =
            std::sqrt(
                testCase.aiWeight * testCase.aiWeight +
                testCase.iaWeight * testCase.iaWeight +
                testCase.aaWeight * testCase.aaWeight);
        EXPECT_NEAR(generatorFrobeniusPerDim, expectedFrobeniusPerDim, 1e-14)
            << testCase.args << ": Pauli-product terms should remain Hilbert-Schmidt orthogonal";

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigensolver(generator);
        ASSERT_EQ(eigensolver.info(), Eigen::Success)
            << testCase.args << ": generator eigendecomposition failed";
        const double spectralNorm = eigensolver.eigenvalues().cwiseAbs().maxCoeff();
        EXPECT_NEAR(spectralNorm, 1.0, 1e-14)
            << testCase.args << ": positive normalized weights should give ||G||_2 = 1";

        Unitary unitaryChannel(testCase.args, noiseRange);
        const ChannelBase& channelBase = unitaryChannel;
        const auto kraus =
            channelBase.GenerateKrausOperators(
                M_PI,
                2);
        ASSERT_EQ(kraus.size(), 1u);

        const Eigen::MatrixXcd expectedUnitary =
            (-std::complex<double>(0, M_PI) * generator / 2.0).exp();
        EXPECT_TRUE(kraus.front().isApprox(expectedUnitary, 1e-10))
            << testCase.args << ": production Kraus operator should equal exp[-i pi G / 2]";

        const Eigen::MatrixXcd id4 = Eigen::MatrixXcd::Identity(4, 4);
        EXPECT_TRUE((kraus.front().adjoint() * kraus.front()).isApprox(id4, 1e-12))
            << testCase.args << ": generated Kraus operator must be unitary";
    }
}

///////////////////////////////////////////
/// @brief Exact unitary metric formulas and inverses agree for supported 1Q axes.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryOneQubitMetricsUseExactInverses) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "faultsim_exact_unitary_one_qubit_metrics");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-9, 1.0, 9};

    for (const std::string axis : {"X", "Y", "Z"}) {
        Unitary channel(axis, noiseRange);
        const ChannelBase& channelBase = channel;
        for (const double strength :
             {0.0, 1e-4, 0.2, 1.0, M_PI}) {
            const double wrstInfidelity =
                std::pow(std::sin(strength / 2.0), 2);
            const double averageInfidelity =
                (2.0 / 3.0) * wrstInfidelity;

            EXPECT_NEAR(
                channel.GetStrength(wrstInfidelity, 1),
                strength,
                1e-10)
                << axis;
            const double resolvedWrstInfidelity =
                channelBase.ResolveChannelInfidelity(
                    averageInfidelity,
                    1,
                    "ChannelInfidelity(AVG)");
            EXPECT_NEAR(
                resolvedWrstInfidelity,
                wrstInfidelity,
                1e-10)
                << axis;

            const auto krausOperators =
                channelBase.GenerateKrausOperators(
                    strength,
                    1);
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    krausOperators),
                averageInfidelity,
                1e-12)
                << axis;
            EXPECT_TRUE(
                (krausOperators.front().adjoint() *
                 krausOperators.front())
                    .isApprox(
                        Eigen::MatrixXcd::Identity(2, 2),
                        1e-12));
        }
        EXPECT_THROW(
            channelBase.ResolveChannelInfidelity(
                0.8,
                1,
                "ChannelInfidelity(AVG)"),
            std::runtime_error);
    }
}

///////////////////////////////////////////
/// @brief Exact weighted 2Q unitary metrics invert the analytical spectrum.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, UnitaryTwoQubitMetricsUseExactSpectrum) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "faultsim_exact_unitary_two_qubit_metrics");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-9, 1.0, 9};
    ////////////////////////////////////////////////////////////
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
                    testCase.aiWeight * firstEigenvalue +
                    testCase.iaWeight * secondEigenvalue +
                    testCase.aaWeight * firstEigenvalue * secondEigenvalue);
            }
        }
        const auto [minimumIt, maximumIt] =
            std::minmax_element(
                eigenvalues.begin(),
                eigenvalues.end());
        const double spectralDiameter =
            *maximumIt - *minimumIt;

        double priorWrstInfidelity = -1.0;
        double priorAverageInfidelity = -1.0;
        for (const double strength :
             {0.0, 1e-4, 0.2, 1.0, M_PI}) {
            const double wrstInfidelity =
                std::pow(
                    std::sin(
                        strength * spectralDiameter / 4.0),
                    2);
            std::complex<double> trace = 0.0;
            for (const double eigenvalue : eigenvalues) {
                trace += std::exp(
                    std::complex<double>(
                        0.0,
                        -0.5 * strength * eigenvalue));
            }
            const double averageInfidelity =
                (16.0 - std::norm(trace)) / 20.0;

            EXPECT_GE(wrstInfidelity + 1e-14, priorWrstInfidelity);
            EXPECT_GE(averageInfidelity + 1e-14, priorAverageInfidelity);
            priorWrstInfidelity = wrstInfidelity;
            priorAverageInfidelity = averageInfidelity;

            EXPECT_NEAR(
                channel.GetStrength(wrstInfidelity, 2),
                strength,
                1e-9)
                << testCase.args;
            const double resolvedWrstInfidelity =
                channelBase.ResolveChannelInfidelity(
                    averageInfidelity,
                    2,
                    "ChannelInfidelity(AVG)");
            const double resolvedStrength =
                channel.GetStrength(
                    resolvedWrstInfidelity,
                    2);
            const auto resolvedKrausOperators =
                channelBase.GenerateKrausOperators(
                    resolvedStrength,
                    2);
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    resolvedKrausOperators),
                averageInfidelity,
                std::max(
                    1e-10,
                    averageInfidelity * 1e-3))
                << testCase.args;

            const auto krausOperators =
                channelBase.GenerateKrausOperators(
                    strength,
                    2);
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    krausOperators),
                averageInfidelity,
                1e-12)
                << testCase.args;
            EXPECT_TRUE(
                (krausOperators.front().adjoint() *
                 krausOperators.front())
                    .isApprox(
                        Eigen::MatrixXcd::Identity(4, 4),
                        1e-12));
        }

        const double maximumWrstInfidelity =
            std::pow(
                std::sin(
                    M_PI * spectralDiameter / 4.0),
                2);
        if (maximumWrstInfidelity + 0.02 <= 1.0) {
            EXPECT_THROW(
                channel.GetStrength(
                    maximumWrstInfidelity + 0.02,
                    2),
                std::runtime_error);
        }
        std::complex<double> maximumTrace = 0.0;
        for (const double eigenvalue : eigenvalues) {
            maximumTrace += std::exp(
                std::complex<double>(
                    0.0,
                    -0.5 * M_PI * eigenvalue));
        }
        const double maximumAverageInfidelity =
            (16.0 - std::norm(maximumTrace)) / 20.0;
        if (maximumAverageInfidelity + 0.02 <= 1.0) {
            EXPECT_THROW(
                channelBase.ResolveChannelInfidelity(
                    maximumAverageInfidelity + 0.02,
                    2,
                    "ChannelInfidelity(AVG)"),
                std::runtime_error);
        }
    }
}

///////////////////////////////////////////
/// @brief Test for nonunitary channel
///
/// This test checks that nonunitary channels match expected behavior
/// and generate appropriate Kraus operators.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryChannel) {
    double testStrength = 0.1;
    int numQubits = 1;
    
    // Test nonunitary channel with 2 operators
    auto nonunitary2Kraus = nonunitary2->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(nonunitary2Kraus.size(), 2) << "Nonunitary(2) should have 2 Kraus operators";
    
    // Test nonunitary channel with 5 operators
    auto nonunitary5Kraus = nonunitary5->GetKrausOperators(testStrength, numQubits);
    EXPECT_EQ(nonunitary5Kraus.size(), 5) << "Nonunitary(5) should have 5 Kraus operators";
    
    // Check that all operators are 2x2 for single qubit
    for (const auto& op : nonunitary2Kraus) {
        EXPECT_EQ(op.rows(), 2) << "Single qubit Kraus operators should be 2x2";
        EXPECT_EQ(op.cols(), 2) << "Single qubit Kraus operators should be 2x2";
    }
    
    for (const auto& op : nonunitary5Kraus) {
        EXPECT_EQ(op.rows(), 2) << "Single qubit Kraus operators should be 2x2";
        EXPECT_EQ(op.cols(), 2) << "Single qubit Kraus operators should be 2x2";
    }
    
    // Test that channel preserves trace
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
    auto result2 = ApplyChannel(nonunitary2Kraus, testState);
    auto result5 = ApplyChannel(nonunitary5Kraus, testState);
    
    EXPECT_NEAR(result2.trace().real(), 1.0, 1e-10) << "Nonunitary(2) should preserve trace";
    EXPECT_NEAR(result5.trace().real(), 1.0, 1e-10) << "Nonunitary(5) should preserve trace";
}

///////////////////////////////////////////
/// @brief Nonunitary alpha variants share the same cached single-qubit Kraus data.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NonunitaryOneQubitIgnoresTwoQubitAlphas) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() / "FaultSimNonunitaryAlphaOneQubit");
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
    Nonunitary baseChannel("2|92001", noiseRange);
    Nonunitary alphaChannel("2|92001|2|1|4", noiseRange);

    const double testInfidelity = 0.02;
    const auto baseKraus = baseChannel.GetKrausOperators(testInfidelity, 1);
    const auto alphaKraus = alphaChannel.GetKrausOperators(testInfidelity, 1);
    EXPECT_TRUE(KrausSetsInduceSameChannel(baseKraus, alphaKraus, 1e-12))
        << "Two-qubit alpha parameters must not alter the single-qubit channel";
}

///////////////////////////////////////////
/// @brief Nonunitary two-qubit construction includes local, correlated, and completion families.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NonunitaryTwoQubitUsesLocalCorrelatedCompletionFamilies) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() / "FaultSimNonunitaryTwoQubitFamilies");
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
    const double testInfidelity = 0.02;
    const std::filesystem::path seedDir =
        GetChannelDir() / ConstructParameterizedIdentifier("Nonunitary", "2|92003", "()", true);
    const std::filesystem::path singleQubitSeedPath = seedDir / "KrausSeed.bin";
    const std::filesystem::path defaultTwoQubitSeedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitKrausSeed_1_1_1.bin";
    const std::filesystem::path weightedTwoQubitSeedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitKrausSeed_2_1_4.bin";
    const std::filesystem::path rightOnlyTwoQubitSeedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitKrausSeed_0_1_0.bin";

    Nonunitary baseChannel("2|92003", noiseRange);
    const auto baseKraus = baseChannel.GetKrausOperators(testInfidelity, 2);
    ASSERT_EQ(baseKraus.size(), 4u)
        << "Nonunitary(2|id) should produce K tensor I, I tensor K, C, and completion";
    ExpectKrausCompletenessIdentity(baseKraus, "Nonunitary default two-qubit", 1e-8);
    ASSERT_TRUE(std::filesystem::exists(singleQubitSeedPath));
    ASSERT_TRUE(std::filesystem::exists(defaultTwoQubitSeedPath));
    const std::filesystem::path stableDistributionDirectory =
        GetChannelDir() /
        baseChannel.GetChannelIdentifier(true) /
        "StableDistributionRegions";
    ASSERT_TRUE(
        std::filesystem::exists(
            stableDistributionDirectory /
            "1q.bin"));
    ASSERT_TRUE(
        std::filesystem::exists(
            stableDistributionDirectory /
            "2q.bin"));
    constexpr double adjacentInfidelity = 1.2e-5;
    constexpr double adjacentInfidelityScale = 1.0 + 1e-6;
    const auto adjacentReferenceDistribution =
        baseChannel.GetQuasiDistribution(
            adjacentInfidelity,
            2);
    const auto adjacentTargetDistribution =
        baseChannel.GetQuasiDistribution(
            adjacentInfidelity *
                adjacentInfidelityScale,
            2);
    ASSERT_EQ(
        adjacentReferenceDistribution.size(),
        adjacentTargetDistribution.size());
    const double adjacentReferenceGamma =
        1.0 -
        adjacentReferenceDistribution.at("I");
    const double adjacentTargetGamma =
        1.0 -
        adjacentTargetDistribution.at("I");
    for (const auto& [label, referenceWeight] :
         adjacentReferenceDistribution) {
        ASSERT_TRUE(
            adjacentTargetDistribution.contains(
                label));
        if (label == "I") {
            continue;
        }
        const double referenceProxyWeight =
            referenceWeight /
            adjacentReferenceGamma;
        const double targetProxyWeight =
            adjacentTargetDistribution.at(label) /
            adjacentTargetGamma;
        EXPECT_GT(
            referenceProxyWeight *
                targetProxyWeight,
            0.0)
            << label;
        EXPECT_LT(
            std::max(
                std::abs(
                    targetProxyWeight /
                    referenceProxyWeight),
                std::abs(
                    referenceProxyWeight /
                    targetProxyWeight)),
            1e4)
            << label;
    }
    const auto singleQubitSeedBytes = ReadBinaryFile(singleQubitSeedPath);

    Nonunitary scaledDefaultChannel("2|92003|2|2|2", noiseRange);
    const auto scaledDefaultKraus = scaledDefaultChannel.GetKrausOperators(testInfidelity, 2);
    EXPECT_TRUE(KrausSetsInduceSameChannel(baseKraus, scaledDefaultKraus, 1e-10))
        << "Equal alpha triples should canonicalize to the same default two-qubit channel";
    EXPECT_EQ(ReadBinaryFile(singleQubitSeedPath), singleQubitSeedBytes)
        << "Equal alpha triples should reuse the base single-qubit Kraus seed";

    Nonunitary weightedChannel("2|92003|2|1|4", noiseRange);
    const auto weightedKraus = weightedChannel.GetKrausOperators(testInfidelity, 2);
    ExpectKrausCompletenessIdentity(weightedKraus, "Nonunitary weighted two-qubit", 1e-8);
    ASSERT_TRUE(std::filesystem::exists(weightedTwoQubitSeedPath));
    EXPECT_NE(defaultTwoQubitSeedPath, weightedTwoQubitSeedPath)
        << "Different reduced alpha triples should be keyed to different two-qubit seed files";
    EXPECT_EQ(ReadBinaryFile(singleQubitSeedPath), singleQubitSeedBytes)
        << "Alpha variants should still share the base single-qubit Kraus seed";

    Nonunitary proportionalWeightedChannel("2|92003|4|2|8", noiseRange);
    EXPECT_EQ(
        proportionalWeightedChannel.GetChannelIdentifier(),
        weightedChannel.GetChannelIdentifier());
    const auto proportionalWeightedKraus =
        proportionalWeightedChannel.GetKrausOperators(testInfidelity, 2);
    EXPECT_TRUE(KrausSetsInduceSameChannel(weightedKraus, proportionalWeightedKraus, 1e-10))
        << "Proportional alpha triples should reuse the same reduced two-qubit seed";

    Nonunitary rightOnlyChannel("2|92003|0|1|0", noiseRange);
    const auto rightOnlyKraus = rightOnlyChannel.GetKrausOperators(testInfidelity, 2);
    ASSERT_EQ(rightOnlyKraus.size(), 2u)
        << "Zero alphas should omit the corresponding Kraus families and keep completion";
    ExpectKrausCompletenessIdentity(rightOnlyKraus, "Nonunitary right-only two-qubit", 1e-8);
    EXPECT_FALSE(std::filesystem::exists(rightOnlyTwoQubitSeedPath))
        << "A zero correlated multiplier should not generate an unused two-qubit seed";
    EXPECT_EQ(ReadBinaryFile(singleQubitSeedPath), singleQubitSeedBytes)
        << "Zero-alpha variants should still share the base single-qubit Kraus seed";
}

///////////////////////////////////////////
/// @brief Two-qubit nonunitary strength resolution reaches each requested WRST infidelity.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NonunitaryTwoQubitStrengthResolutionReachesTargets) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() / "FaultSimNonunitaryTwoQubitStrengthResolution");
    const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
    const std::tuple<double, double, std::size_t> noiseRange = {
        targetInfidelities.front(),
        targetInfidelities.back(),
        targetInfidelities.size()};
    Nonunitary channel("5|1", noiseRange);

    for (const double targetInfidelity : targetInfidelities) {
        SCOPED_TRACE("target infidelity=" + ToScientificString(targetInfidelity));
        const Eigen::MatrixXd channelPTM = channel.GetPauliTransferMatrix(targetInfidelity, 2);
        const double achievedInfidelity = CalculateChannelInfidelity(channelPTM);
        EXPECT_NEAR(
            achievedInfidelity,
            targetInfidelity,
            std::max(1e-10, targetInfidelity * 5e-3));
    }
}

///////////////////////////////////////////
/// @brief Test for nonunitary with fixed ratios channel
///
/// This test checks that nonunitary with fixed ratios channels match expected behavior
/// and generate appropriate Kraus operators.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryWithFixedRatiosChannel) {
    double testInfidelity = 0.1;
    int numQubits = 1;
    
    // Test nonunitary with fixed ratios channel with 3 operators
    auto samplingDistribution3NIT = fixedRatios3->GetQuasiDistribution(testInfidelity, numQubits);
    EXPECT_EQ(samplingDistribution3NIT.size(), 3 + 1) << "NonunitaryWithFixedRatios(3) should have 3 non-identity channels and 1 identity channel in the single qubit decomposition";
    
    // Test nonunitary with fixed ratios channel with 10 operators
    auto samplingDistribution10NIT = fixedRatios10->GetQuasiDistribution(testInfidelity, numQubits);
    EXPECT_EQ(samplingDistribution10NIT.size(), 10 + 1) << "NonunitaryWithFixedRatios(10) should have 10 non-identity channels and 1 identity channel in the single qubit decomposition";
    
    // Test that channel preserves trace
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
    auto krausOps3 = fixedRatios3->GetKrausOperators(testInfidelity, numQubits);
    auto krausOps10 = fixedRatios10->GetKrausOperators(testInfidelity, numQubits);
    auto result3 = ApplyChannel(krausOps3, testState);
    auto result10 = ApplyChannel(krausOps10, testState);
    
    EXPECT_NEAR(result3.trace().real(), 1.0, 1e-3) << "NonunitaryWithFixedRatios(3) should preserve trace";
    EXPECT_NEAR(result10.trace().real(), 1.0, 1e-3) << "NonunitaryWithFixedRatios(10) should preserve trace";
}

///////////////////////////////////////////
/// @brief Channels expose only mathematically parameter-independent conditional distributions.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief Specialized zero-tolerance distributions delegate positive tolerances to certification.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, SpecializedQuasiDistributionsHonorApproximationTolerance) {
    const double targetInfidelity = 1e-3;
    const double approximationTolerance = 0.05;
    PauliTwirling pauliTwirling("AmplitudeDamping", testNoiseRange);
    StochasticStabilizer stochasticStabilizer("3|97501", testNoiseRange);
    const std::vector<ChannelBase*> channels = {
        balancedDepolarizing.get(),
        fixedRatios3.get(),
        &pauliTwirling,
        &stochasticStabilizer};

    const auto ProxyNegativity = [](
        const std::unordered_map<std::string, double>& distribution) {
        const double identityWeight = distribution.contains("I")
            ? distribution.at("I")
            : 0.0;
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
        const auto exact = channel->GetQuasiDistribution(
            targetInfidelity,
            1,
            0.0);
        const auto approximate = channel->GetQuasiDistribution(
            targetInfidelity,
            1,
            approximationTolerance);
        EXPECT_LE(
            ProxyNegativity(approximate),
            ProxyNegativity(exact) + 1e-12);

        const auto& basis = GetStabilizerChannelPTMs(1);
        const Eigen::MatrixXd targetPTM =
            channel->GetPauliTransferMatrix(targetInfidelity, 1);
        Eigen::MatrixXd reconstructedPTM =
            Eigen::MatrixXd::Zero(
                targetPTM.rows(),
                targetPTM.cols());
        double coefficientSum = 0.0;
        for (const auto& [label, coefficient] : approximate) {
            ASSERT_TRUE(basis.contains(label));
            coefficientSum += coefficient;
            reconstructedPTM += coefficient * basis.at(label);
        }
        EXPECT_NEAR(coefficientSum, 1.0, 1e-12);
        EXPECT_LE(
            (reconstructedPTM - targetPTM).norm() /
                std::max(1.0, targetPTM.norm()),
            approximationTolerance + 1e-12);
        const auto approximateKraus = ConstructKrausFromChoi(
            ConstructChoiFromPTM(reconstructedPTM));
        EXPECT_NEAR(
            CalculateChannelInfidelity(approximateKraus),
            targetInfidelity,
            targetInfidelity * 1e-3);
    }

    EXPECT_THROW(
        balancedDepolarizing->GetQuasiDistribution(
            targetInfidelity,
            1,
            -0.01),
        std::invalid_argument);
    EXPECT_THROW(
        stochasticStabilizer.GetSamplingDistribution(
            targetInfidelity,
            1,
            1.01),
        std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Nested wrapper invalidation clears tolerance-specific decomposition caches.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, NestedApproximateDistributionCachesInvalidateRecursively) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimNestedApproximateDistributionInvalidation");
    const std::tuple<double, double, std::size_t> noiseRange = {
        1e-4,
        1e-2,
        3};
    const double targetInfidelity = 1e-3;
    const double approximationTolerance = 0.05;
    const std::vector<std::string> wrappedChannels = {
        "PauliTwirling(AmplitudeDamping)",
        "Mixture(2|Depolarizing|1|Unitary(Z))",
        "Composition(2|AmplitudeDamping|1|Unitary(Z))"};

    for (const std::string& channelIdentifier : wrappedChannels) {
        Channel channel(channelIdentifier, noiseRange);
        channel().GetQuasiDistribution(
            targetInfidelity,
            1,
            approximationTolerance);
        const auto approximateCacheDirectory =
            GetChannelDir() /
            channel().GetChannelIdentifier(true) /
            "ApproximateQuasiDistributions";
        ASSERT_TRUE(std::filesystem::exists(approximateCacheDirectory));

        const auto priorClearDataTargets = CLEAR_DATA_TARGETS;
        CLEAR_DATA_TARGETS = {
            channelIdentifier.starts_with("PauliTwirling")
                ? "AmplitudeDamping"
                : channelIdentifier.starts_with("Mixture")
                    ? "Unitary(Z)"
                    : "AmplitudeDamping"};
        Channel invalidatingChannel(channelIdentifier, noiseRange);
        CLEAR_DATA_TARGETS = priorClearDataTargets;
        EXPECT_FALSE(std::filesystem::exists(approximateCacheDirectory));
    }
}

///////////////////////////////////////////
/// @brief Approximate decomposition caches reject physically stale distribution data.
///////////////////////////////////////////
TEST_F(ChannelImplementationsStandaloneTest, ApproximateDistributionCachesRegenerateInvalidFiles) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimApproximateDistributionCacheValidation");
    const std::tuple<double, double, std::size_t> noiseRange = {
        1e-4,
        1e-2,
        3};
    constexpr double targetInfidelity = 1e-3;
    constexpr double approximationTolerance = 0.05;
    AmplitudeDamping channel("", noiseRange);
    const auto expectedQuasi = channel.GetQuasiDistribution(
        targetInfidelity,
        1,
        approximationTolerance);
    const auto expectedSampling = channel.GetSamplingDistribution(
        targetInfidelity,
        1,
        approximationTolerance);
    const std::filesystem::path toleranceDirectory =
        "Tolerance_" +
        std::to_string(QuantizeDouble(approximationTolerance));
    const std::string distributionFile =
        "1q_" +
        std::to_string(QuantizeDouble(targetInfidelity)) +
        ".bin";
    const std::filesystem::path channelDirectory =
        GetChannelDir() /
        channel.GetChannelIdentifier(true);
    const std::filesystem::path quasiPath =
        channelDirectory /
        "ApproximateQuasiDistributions" /
        toleranceDirectory /
        distributionFile;
    const std::filesystem::path samplingPath =
        channelDirectory /
        "ApproximateSamplingDistributions" /
        toleranceDirectory /
        distributionFile;

    WriteDistributionFile(quasiPath, {{"I", 1.0}});
    AmplitudeDamping reloadedQuasiChannel("", noiseRange);
    EXPECT_EQ(
        reloadedQuasiChannel.GetQuasiDistribution(
            targetInfidelity,
            1,
            approximationTolerance),
        expectedQuasi);

    WriteDistributionFile(samplingPath, {{"I", 1.0}});
    AmplitudeDamping reloadedSamplingChannel("", noiseRange);
    EXPECT_EQ(
        reloadedSamplingChannel.GetSamplingDistribution(
            targetInfidelity,
            1,
            approximationTolerance),
        expectedSampling);
}

///////////////////////////////////////////
/// @brief Balanced depolarizing strength and AVG-to-WRST conversion use the exact dimension formula.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, BalancedDepolarizingUsesAnalyticPhysicalMetricMapping) {
    constexpr double targetInfidelity = 0.1;
    EXPECT_NEAR(
        balancedDepolarizing->GetStrength(targetInfidelity, 1),
        0.15,
        1e-12);
    EXPECT_NEAR(
        balancedDepolarizing->GetStrength(targetInfidelity, 2),
        0.125,
        1e-12);
    EXPECT_DOUBLE_EQ(
        balancedDepolarizing->ResolveChannelInfidelity(
            targetInfidelity,
            1,
            "ChannelInfidelity(AVG)"),
        targetInfidelity);
    EXPECT_DOUBLE_EQ(
        balancedDepolarizing->ResolveChannelInfidelity(
            targetInfidelity,
            2,
            "ChannelInfidelity(AVG)"),
        targetInfidelity);
}

///////////////////////////////////////////
/// @brief Fresh fixed-ratio generation should avoid deterministic [-1, 2] ratios.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoTermRatiosHaveBoundedNonzeroNegativity) {
    const auto ratios = GenerateFreshFixedRatios(
        "2|90001",
        std::filesystem::temp_directory_path() / "FaultSimFixedRatiosTwoTermGeneration");
    const RatioSummary summary = SummarizeRatios(ratios);

    ASSERT_EQ(ratios.size(), 2u);
    EXPECT_EQ(summary.negativeCount, 1);
    EXPECT_EQ(summary.positiveCount, 1);
    EXPECT_NEAR(summary.sum, 1.0, 1e-12);
    EXPECT_GE(summary.negativeMass, 1e-2 * (1.0 - 1e-12));
    EXPECT_LE(summary.negativeMass, 0.99 * (1.0 + 1e-12));

    bool hasOldNegativeCoefficient = false;
    bool hasOldPositiveCoefficient = false;
    for (const auto& [_, value] : ratios) {
        hasOldNegativeCoefficient = hasOldNegativeCoefficient || std::abs(value + 1.0) < 1e-12;
        hasOldPositiveCoefficient = hasOldPositiveCoefficient || std::abs(value - 2.0) < 1e-12;
    }
    EXPECT_FALSE(hasOldNegativeCoefficient && hasOldPositiveCoefficient)
        << "Two-term generation should not be forced to [-1, 2].";
}

///////////////////////////////////////////
/// @brief Higher-term fixed-ratio generation should split bounded negativity.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, HigherTermRatiosHaveMixedSignsAndBoundedNegativity) {
    const auto ratios = GenerateFreshFixedRatios(
        "5|90002",
        std::filesystem::temp_directory_path() / "FaultSimFixedRatiosHigherTermGeneration");
    const RatioSummary summary = SummarizeRatios(ratios);

    ASSERT_EQ(ratios.size(), 5u);
    EXPECT_GE(summary.negativeCount, 1);
    EXPECT_GE(summary.positiveCount, 1);
    EXPECT_NEAR(summary.sum, 1.0, 1e-12);
    EXPECT_GE(summary.negativeMass, 1e-2 * (1.0 - 1e-12));
    EXPECT_LE(summary.negativeMass, 0.99 * (1.0 + 1e-12));
}

///////////////////////////////////////////
/// @brief Fixed-ratio correlated labels use only selected single-qubit stabilizer labels.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoQubitCorrelatedLabelsRespectSelectedSingleQubitSet) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() / "FaultSimFixedRatiosCorrelatedLabels");
    const std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.05, 3};
    const double testInfidelity = 0.02;
    NonunitaryWithFixedRatios channel("3|92002", noiseRange);

    const std::filesystem::path seedDir =
        GetChannelDir() / channel.GetChannelIdentifier(true);
    const std::filesystem::path ratioPath = seedDir / "NonidentityRatios.bin";
    const std::filesystem::path defaultCorrelatedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitCorrelatedLabels_1_1_1.bin";
    const std::filesystem::path weightedCorrelatedPath =
        seedDir / "TwoQubitSeeds" / "TwoQubitCorrelatedLabels_2_1_5.bin";
    const auto ratios = ReadNonidentityRatios(ratioPath);
    const auto correlatedLabels = ReadTwoQubitCorrelatedLabels(defaultCorrelatedPath);
    ASSERT_EQ(correlatedLabels.size(), ratios.size());

    NonunitaryWithFixedRatios weightedChannel("3|92002|2|1|5", noiseRange);
    const auto weightedKraus = weightedChannel.GetKrausOperators(testInfidelity, 2);
    ASSERT_FALSE(weightedKraus.empty());
    const int weightedKrausDim = weightedKraus[0].rows();
    Eigen::MatrixXcd weightedKrausSum =
        Eigen::MatrixXcd::Zero(weightedKrausDim, weightedKrausDim);
    for (const auto& K : weightedKraus) {
        weightedKrausSum += K.adjoint() * K;
    }
    EXPECT_TRUE(weightedKrausSum.isApprox(
        Eigen::MatrixXcd::Identity(weightedKrausDim, weightedKrausDim), 1e-8));
    ASSERT_TRUE(std::filesystem::exists(defaultCorrelatedPath));
    ASSERT_TRUE(std::filesystem::exists(weightedCorrelatedPath));
    EXPECT_EQ(ReadNonidentityRatios(ratioPath), ratios)
        << "Optional fixed-ratio weights should not change the selected S_i set";
    EXPECT_NE(defaultCorrelatedPath, weightedCorrelatedPath)
        << "Different reduced fixed-ratio triples should be keyed to different two-qubit D_i files";

    const auto weightedCorrelatedBytes = ReadBinaryFile(weightedCorrelatedPath);
    NonunitaryWithFixedRatios proportionalWeightedChannel("3|92002|4|2|10", noiseRange);
    EXPECT_EQ(
        proportionalWeightedChannel.GetChannelIdentifier(),
        weightedChannel.GetChannelIdentifier());
    const auto weightedCorrelatedLabels = ReadTwoQubitCorrelatedLabels(weightedCorrelatedPath);
    EXPECT_EQ(
        ReadBinaryFile(weightedCorrelatedPath),
        weightedCorrelatedBytes)
        << "Proportional fixed-ratio triples should reuse the same reduced D_i map";

    std::unordered_set<std::string> selectedLabels;
    for (const auto& [label, _] : ratios) {
        selectedLabels.insert(label);
    }

    const auto& layouts = GetStabilizerChannelCircuitLayouts(2);
    const auto ExpectAllowedCorrelatedLabels =
        [&](const std::unordered_map<std::string, std::string>& labels) {
            ASSERT_EQ(labels.size(), ratios.size());
            for (const auto& [singleQubitLabel, twoQubitLabel] : labels) {
                ASSERT_TRUE(ratios.contains(singleQubitLabel));
                ASSERT_TRUE(layouts.contains(twoQubitLabel));

                bool containsMatchingLabel = false;
                for (const auto& cycle : layouts.at(twoQubitLabel)) {
                    for (const auto& [operation, qubits] : cycle) {
                        (void)(qubits);
                        if (operation == "I" ||
                            operation == "CNOT" ||
                            operation == "iSWAP" ||
                            operation == "SWAP") {
                            continue;
                        }
                        EXPECT_TRUE(selectedLabels.contains(operation))
                            << "Two-qubit label " << twoQubitLabel
                            << " contains operation outside selected S_set: " << operation;
                        if (operation == singleQubitLabel) {
                            containsMatchingLabel = true;
                        }
                    }
                }
                EXPECT_TRUE(containsMatchingLabel)
                    << "Selected D_i " << twoQubitLabel
                    << " must contain matching S_i " << singleQubitLabel;
            }
        };
    ExpectAllowedCorrelatedLabels(correlatedLabels);
    ExpectAllowedCorrelatedLabels(weightedCorrelatedLabels);
}

///////////////////////////////////////////
/// @brief Fixed-ratio two-qubit quasi-distribution reconstructs the direct PTM.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, TwoQubitQuasiDistributionReconstructsGeneratedPtm) {
    const auto& stabilizerChannelPTMs = GetStabilizerChannelPTMs(2);
    const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
    const std::tuple<double, double, std::size_t> noiseRange = {
        targetInfidelities.front(),
        targetInfidelities.back(),
        targetInfidelities.size()};

    for (std::size_t attempt = 0; attempt < 2; ++attempt) {
        ScopedResourcesPath scopedResources(
            std::filesystem::temp_directory_path() /
            ("FaultSimFixedRatiosQuasiDistribution_" + std::to_string(attempt)));
        NonunitaryWithFixedRatios channel("3|92004|2|1|5", noiseRange);
        double wrstStrengthPerInfidelity = 0.0;

        for (const double targetInfidelity : targetInfidelities) {
            SCOPED_TRACE(
                "attempt=" + std::to_string(attempt) +
                ", target infidelity=" + ToScientificString(targetInfidelity));
            const double channelStrength =
                channel.ComputeChannelStrengthAtTargetInfidelity(
                    targetInfidelity,
                    2);
            if (wrstStrengthPerInfidelity == 0.0) {
                wrstStrengthPerInfidelity =
                    channelStrength / targetInfidelity;
            } else {
                EXPECT_NEAR(
                    channelStrength / targetInfidelity,
                    wrstStrengthPerInfidelity,
                    wrstStrengthPerInfidelity * 1e-12);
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
            EXPECT_NEAR(probabilitySum, 1.0, 1e-8);
            EXPECT_TRUE(channelPTM.isApprox(reconstructedPTM, 1e-8))
                << "Two-qubit fixed-ratio quasi-distribution should reconstruct the generated PTM";

            if (targetInfidelity >= 1e-2) {
                double achievedInfidelity = 0.0;
                for (std::size_t evaluation = 0; evaluation < 20; ++evaluation) {
                    achievedInfidelity = std::max(
                        achievedInfidelity,
                        CalculateChannelInfidelity(
                            channel.GetKrausOperators(
                                targetInfidelity,
                                2)));
                }
                EXPECT_NEAR(
                    achievedInfidelity,
                    targetInfidelity,
                    targetInfidelity * 5e-2);
            }
        }

        for (const double targetAverageInfidelity :
             targetInfidelities) {
            SCOPED_TRACE(
                "attempt=" + std::to_string(attempt) +
                ", target average infidelity=" +
                ToScientificString(
                    targetAverageInfidelity));
            const double resolvedWrstInfidelity =
                channel.ResolveChannelInfidelity(
                    targetAverageInfidelity,
                    2,
                    "ChannelInfidelity(AVG)");
            const double achievedAverageInfidelity =
                CalculateAverageChannelInfidelity(
                    channel.GetKrausOperators(
                        resolvedWrstInfidelity,
                        2));
            EXPECT_NEAR(
                achievedAverageInfidelity,
                targetAverageInfidelity,
                std::max(
                    1e-12,
                    targetAverageInfidelity * 1e-9));
        }
    }
}

///////////////////////////////////////////
/// @brief Fixed-ratio strength mappings remain linear for multiple 1Q and 2Q channels.
///////////////////////////////////////////
TEST(NonunitaryWithFixedRatiosGenerationTest, OneAndTwoQubitMetricMappingsAreLinear) {
    const std::vector<double> targetInfidelities = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
    const std::tuple<double, double, std::size_t> noiseRange = {
        targetInfidelities.front(),
        targetInfidelities.back(),
        targetInfidelities.size()};
    const std::vector<std::string> channelArguments = {
        "3|92005",
        "4|92006|1|3|2",
        "5|92007|4|1|3"};

    for (std::size_t channelIndex = 0;
         channelIndex < channelArguments.size();
         ++channelIndex) {
        ScopedResourcesPath scopedResources(
            std::filesystem::temp_directory_path() /
            ("FaultSimFixedRatioLinearMapping_" +
             std::to_string(channelIndex)));
        NonunitaryWithFixedRatios channel(
            channelArguments[channelIndex],
            noiseRange);

        for (const std::size_t numQubits :
             std::vector<std::size_t>{1, 2}) {
            double wrstStrengthPerInfidelity = 0.0;
            double averageStrengthPerInfidelity = 0.0;

            for (const double targetInfidelity :
                 targetInfidelities) {
                SCOPED_TRACE(
                    "channel=" +
                    channelArguments[channelIndex] +
                    ", arity=" +
                    std::to_string(numQubits) +
                    ", target=" +
                    ToScientificString(targetInfidelity));
                const double wrstStrength =
                    channel.ComputeChannelStrengthAtTargetInfidelity(
                        targetInfidelity,
                        numQubits);
                if (wrstStrengthPerInfidelity == 0.0) {
                    wrstStrengthPerInfidelity =
                        wrstStrength / targetInfidelity;
                } else {
                    EXPECT_NEAR(
                        wrstStrength / targetInfidelity,
                        wrstStrengthPerInfidelity,
                        wrstStrengthPerInfidelity * 1e-12);
                }

                const double averageStrength =
                    channel.ComputeChannelStrengthAtTargetAverageInfidelity(
                        targetInfidelity,
                        numQubits);
                if (averageStrengthPerInfidelity == 0.0) {
                    averageStrengthPerInfidelity =
                        averageStrength /
                        targetInfidelity;
                } else {
                    EXPECT_NEAR(
                        averageStrength /
                            targetInfidelity,
                        averageStrengthPerInfidelity,
                        averageStrengthPerInfidelity *
                            1e-12);
                }

                const double resolvedWrstInfidelity =
                    channel.ResolveChannelInfidelity(
                        targetInfidelity,
                        numQubits,
                        "ChannelInfidelity(AVG)");
                EXPECT_NEAR(
                    CalculateAverageChannelInfidelity(
                        channel.GetKrausOperators(
                            resolvedWrstInfidelity,
                            numQubits)),
                    targetInfidelity,
                    std::max(
                        1e-12,
                        targetInfidelity * 1e-9));
            }
        }
    }
}

///////////////////////////////////////////
/// @brief Check nonempty Kraus and PTM representations for several channel types.
///
/// Quasi-distribution behavior is checked separately.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, KrausAndPtmDimensionsAcrossChannelFamilies) {
    // Exercise Kraus and PTM access independently of quasi-distribution assertions.
    
    double testInfidelity = 0.05;
    int numQubits = 1;
    
    // Test that we can get Kraus operators (which is public)
    auto balancedKraus = balancedDepolarizing->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(balancedKraus.empty()) << "Should be able to get Kraus operators";
    
    auto amplitudeKraus = amplitudeDamping->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(amplitudeKraus.empty()) << "Should be able to get Kraus operators";
    
    auto unitaryKraus = xRotation->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(unitaryKraus.empty()) << "Should be able to get Kraus operators";
    
    auto nonunitaryKraus = nonunitary2->GetKrausOperators(testInfidelity, numQubits);
    EXPECT_FALSE(nonunitaryKraus.empty()) << "Should be able to get Kraus operators";
    
    // Test that we can get PTM (which is public)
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

///////////////////////////////////////////
/// @brief Test for channel sampling distributions
///
/// This test checks that different channel types generate
/// appropriate sampling distributions.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelSamplingDistributions) {
    double testInfidelity = 0.05;
    int numQubits = 1;
    
    // Test depolarizing channel sampling distribution
    const auto& depolarizingSampling = balancedDepolarizing->GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_FALSE(depolarizingSampling.empty()) << "Depolarizing sampling distribution should not be empty";
    
    // Check that distribution sums to 1
    double sum = 0.0;
    for (const auto& [operation, weight] : depolarizingSampling) {
        sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-10) << "Depolarizing sampling distribution should sum to 1";
    
    // Test amplitude damping channel sampling distribution
    const auto& amplitudeSampling = amplitudeDamping->GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_FALSE(amplitudeSampling.empty()) << "Amplitude damping sampling distribution should not be empty";
    
    sum = 0.0;
    for (const auto& [operation, weight] : amplitudeSampling) {
        sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-10) << "Amplitude damping sampling distribution should sum to 1";
    
    // Test unitary channel sampling distribution
    const auto& unitarySampling = xRotation->GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_FALSE(unitarySampling.empty()) << "Unitary sampling distribution should not be empty";
    
    sum = 0.0;
    for (const auto& [operation, weight] : unitarySampling) {
        sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-10) << "Unitary sampling distribution should sum to 1";
    
    // Test nonunitary channel sampling distribution
    const auto& nonunitarySampling = nonunitary2->GetSamplingDistribution(testInfidelity, numQubits);
    EXPECT_FALSE(nonunitarySampling.empty()) << "Nonunitary sampling distribution should not be empty";
    
    sum = 0.0;
    for (const auto& [operation, weight] : nonunitarySampling) {
        sum += weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-10) << "Nonunitary sampling distribution should sum to 1";
}

////////////////////////////////////////////////////////////
/// @brief Verify generic single qubit stable distributions retain support.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, GenericSingleQubitStableDistributionsRetainSupport) {
    const std::vector<std::pair<std::string, ChannelBase*>> channels = {
        {"AmplitudeDamping", amplitudeDamping.get()},
        {"Unitary(X)", xRotation.get()},
        {"Nonunitary(5|1)", nonunitary5.get()}};
    const std::vector<double> targetInfidelities = {
        1e-8,
        1e-5,
        1e-3,
        1e-1,
        2e-1};
    const auto& stabilizerPTMs =
        GetStabilizerChannelPTMs(1);

    for (const auto& [channelIdentifier, channel] : channels) {
        SCOPED_TRACE(channelIdentifier);
        const std::vector<StableChannelDistributionRegion>* regionsPtr = nullptr;
        ASSERT_NO_THROW(
            regionsPtr =
                &channel->GetStableChannelDistributionRegions(1));
        const auto& regions = *regionsPtr;
        ASSERT_FALSE(regions.empty()) << channelIdentifier;
        EXPECT_EQ(
            regions.front().minimumChannelInfidelityLane,
            QuantizeDouble(1e-8));
        EXPECT_GT(
            regions.back().maximumChannelInfidelityLaneExclusive,
            QuantizeDouble(1e-1));
        for (std::size_t regionIndex = 1;
             regionIndex < regions.size();
             ++regionIndex) {
            EXPECT_EQ(
                regions[regionIndex - 1]
                    .maximumChannelInfidelityLaneExclusive,
                regions[regionIndex]
                    .minimumChannelInfidelityLane);
        }

        for (const double targetInfidelity : targetInfidelities) {
            SCOPED_TRACE(
                channelIdentifier +
                ", infidelity=" +
                ToScientificString(targetInfidelity));
            const auto distribution =
                channel->GetQuasiDistribution(
                    targetInfidelity,
                    1);
            const std::int64_t targetLane =
                QuantizeDouble(targetInfidelity);
            const auto regionIt = std::find_if(
                regions.begin(),
                regions.end(),
                [targetLane](
                    const StableChannelDistributionRegion& region) {
                  return targetLane >=
                             region.minimumChannelInfidelityLane &&
                      targetLane <
                             region.maximumChannelInfidelityLaneExclusive;
                });
            ASSERT_NE(regionIt, regions.end());
            const auto& stableDistribution =
                regionIt->referenceDistribution;
            ASSERT_EQ(
                distribution.size(),
                stableDistribution.size());

            Eigen::MatrixXd reconstructedPTM =
                Eigen::MatrixXd::Zero(4, 4);
            double weightSum = 0.0;
            for (const auto& [label, weight] : distribution) {
                ASSERT_TRUE(stableDistribution.contains(label));
                reconstructedPTM +=
                    weight *
                    stabilizerPTMs.at(label);
                weightSum += weight;
            }
            EXPECT_NEAR(weightSum, 1.0, 1e-8);
            EXPECT_TRUE(
                channel->GetPauliTransferMatrix(
                    targetInfidelity,
                    1)
                    .isApprox(
                        reconstructedPTM,
                        1e-8));

            const auto& samplingDistribution =
                channel->GetSamplingDistribution(
                    targetInfidelity,
                    1);
            double samplingWeightSum = 0.0;
            for (const auto& [label, weight] :
                 samplingDistribution) {
                EXPECT_TRUE(distribution.contains(label));
                EXPECT_TRUE(std::isfinite(weight));
                EXPECT_GE(weight, 0.0);
                samplingWeightSum += weight;
            }
            EXPECT_NEAR(samplingWeightSum, 1.0, 1e-8);
        }
        EXPECT_GT(
            regions.back().maximumChannelInfidelityLaneExclusive,
            QuantizeDouble(targetInfidelities.back()));
    }
}

///////////////////////////////////////////
/// @brief Test for multi-qubit channel operations
///
/// This test checks that channels match expected behavior for multi-qubit systems.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, MultiQubitChannelOperations) {
    double testStrength = 0.1;
    int numQubits = 2;
    
    // Test depolarizing channel for 2 qubits
    auto depolarizingKraus = balancedDepolarizing->GetKrausOperators(testStrength, numQubits);
    EXPECT_FALSE(depolarizingKraus.empty()) << "2-qubit depolarizing Kraus operators should not be empty";
    
    // Check that all Kraus operators are 4x4 for 2 qubits
    for (const auto& op : depolarizingKraus) {
        EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
        EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
    }
    
    // Test amplitude damping channel for 2 qubits
    auto amplitudeKraus = amplitudeDamping->GetKrausOperators(testStrength, numQubits);
    EXPECT_FALSE(amplitudeKraus.empty()) << "2-qubit amplitude damping Kraus operators should not be empty";
    
    // Check that all Kraus operators are 4x4 for 2 qubits
    for (const auto& op : amplitudeKraus) {
        EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
        EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
    }
    
    // Test unitary channel for 2 qubits
    auto unitaryKraus = xRotation->GetKrausOperators(testStrength, numQubits);
    EXPECT_FALSE(unitaryKraus.empty()) << "2-qubit unitary Kraus operators should not be empty";
    
    // Check that all Kraus operators are 4x4 for 2 qubits
    for (const auto& op : unitaryKraus) {
        EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
        EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
    }
    
    // Test nonunitary channel for 2 qubits
    auto nonunitaryKraus = nonunitary2->GetKrausOperators(testStrength, numQubits);
    EXPECT_FALSE(nonunitaryKraus.empty()) << "2-qubit nonunitary Kraus operators should not be empty";
    
    // Check that all Kraus operators are 4x4 for 2 qubits
    for (const auto& op : nonunitaryKraus) {
        EXPECT_EQ(op.rows(), 4) << "2-qubit Kraus operators should be 4x4";
        EXPECT_EQ(op.cols(), 4) << "2-qubit Kraus operators should be 4x4";
    }
}

///////////////////////////////////////////
/// @brief Test for channel strength optimization
///
/// Checks that resolved strengths lie in (0, 1) for the selected target;
/// metric round trips are covered by separate tests.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ResolvedStrengthIsWithinUnitInterval) {
    double targetInfidelity = 0.05;
    int numQubits = 1;
    
    // Test depolarizing channel strength optimization
    auto depolarizingStrength = balancedDepolarizing->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(depolarizingStrength, 0.0) << "Depolarizing channel strength should be positive";
    EXPECT_LT(depolarizingStrength, 1.0) << "Depolarizing channel strength should be less than 1";
    
    // Test amplitude damping channel strength optimization
    auto amplitudeStrength = amplitudeDamping->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(amplitudeStrength, 0.0) << "Amplitude damping channel strength should be positive";
    EXPECT_LT(amplitudeStrength, 1.0) << "Amplitude damping channel strength should be less than 1";
    
    // Test unitary channel strength optimization
    auto unitaryStrength = xRotation->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(unitaryStrength, 0.0) << "Unitary channel strength should be positive";
    EXPECT_LT(unitaryStrength, 1.0) << "Unitary channel strength should be less than 1";
    
    // Test nonunitary channel strength optimization
    auto nonunitaryStrength = nonunitary2->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(nonunitaryStrength, 0.0) << "Nonunitary channel strength should be positive";
    EXPECT_LT(nonunitaryStrength, 1.0) << "Nonunitary channel strength should be less than 1";
    
    // Test nonunitary with fixed ratios channel strength optimization
    auto fixedRatiosStrength = fixedRatios3->GetStrength(targetInfidelity, numQubits);
    EXPECT_GT(fixedRatiosStrength, 0.0) << "NonunitaryWithFixedRatios channel strength should be positive";
    EXPECT_LT(fixedRatiosStrength, 1.0) << "NonunitaryWithFixedRatios channel strength should be less than 1";
}

////////////////////////////////////////////////////////////
/// @brief New mixed-unitary channel identifiers normalize and reject malformed inputs.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, ArgumentNormalizationAndFactoryRegistration) {
    EXPECT_EQ(
        NonunitaryWithUnitaryKraus::NormalizeArgumentFormat(" 2 | 03 "),
        "2|3");
    EXPECT_EQ(
        NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2|3|0.5"),
        "2|3");
    EXPECT_EQ(
        NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2|3|0.99"),
        "2|3|0.99");
    EXPECT_EQ(
        NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("3|4|0.3333333333333333"),
        "3|4");
    EXPECT_THROW(
        NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("1|0"),
        std::invalid_argument);
    EXPECT_THROW(
        NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2|0|-0.1"),
        std::invalid_argument);
    EXPECT_THROW(
        NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2|0|1.1"),
        std::invalid_argument);
    EXPECT_THROW(
        NonunitaryWithUnitaryKraus::NormalizeArgumentFormat("2,0,0.5"),
        std::invalid_argument);

    const std::string canonicalMixture =
        Mixture::NormalizeArgumentFormat(
            "2|Depolarizing|1|Unitary(z)");
    EXPECT_EQ(
        canonicalMixture,
        "0.6666666666666666|Depolarizing(X:1|Y:1|Z:1)|0.3333333333333333|Unitary(Z)");
    EXPECT_EQ(
        Mixture::NormalizeArgumentFormat(
            "1|Unitary(Z)|2|Depolarizing"),
        canonicalMixture);
    EXPECT_EQ(
        Channel::ConstructChannelIdentifier(
            "Mixture(2|Depolarizing|1|Unitary(z))"),
        "Mixture(" + canonicalMixture + ")");

    EXPECT_THROW(
        Mixture::NormalizeArgumentFormat("1|Depolarizing"),
        std::invalid_argument);
    EXPECT_THROW(
        Mixture::NormalizeArgumentFormat("0|Depolarizing|1|Unitary(Z)"),
        std::invalid_argument);
    EXPECT_THROW(
        Mixture::NormalizeArgumentFormat("-1|Depolarizing|1|Unitary(Z)"),
        std::invalid_argument);
    EXPECT_THROW(
        Mixture::NormalizeArgumentFormat("nan|Depolarizing|1|Unitary(Z)"),
        std::invalid_argument);
    EXPECT_THROW(
        Mixture::NormalizeArgumentFormat("1|Depolarizing|1|Depolarizing"),
        std::invalid_argument);
    EXPECT_THROW(
        Mixture::NormalizeArgumentFormat("1|UnknownChannel|1|Unitary(Z)"),
        std::invalid_argument);
    EXPECT_THROW(
        Mixture::NormalizeArgumentFormat("1|Depolarizing|1|Unitary(Z"),
        std::invalid_argument);

    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimMixedUnitaryFactory");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-6, 1e-2, 5};
    Channel randomUnitaryMixture(
        "NonunitaryWithUnitaryKraus(2|73001|0.9)",
        noiseRange);
    Channel channelMixture(
        "Mixture(2|Depolarizing|1|Unitary(Z))",
        noiseRange);
    EXPECT_EQ(
        randomUnitaryMixture().GetChannelIdentifier(),
        "NonunitaryWithUnitaryKraus(2|73001|0.9)");
    EXPECT_EQ(
        channelMixture().GetChannelIdentifier(),
        "Mixture(" + canonicalMixture + ")");
    EXPECT_EQ(
        randomUnitaryMixture().Clone()->GetChannelIdentifier(),
        randomUnitaryMixture().GetChannelIdentifier());
    EXPECT_EQ(
        channelMixture().Clone()->GetChannelIdentifier(),
        channelMixture().GetChannelIdentifier());

    const std::string persistentMixtureIdentifier =
        "Mixture(0.9999|Depolarizing|0.0001|Unitary(Z))";
    Channel persistentMixture(
        persistentMixtureIdentifier,
        noiseRange);
    EXPECT_NO_THROW(
        (void)persistentMixture().GetKrausOperators(
            1e-3,
            1));
    EXPECT_NO_THROW(
        (void)Channel(
            persistentMixtureIdentifier,
            noiseRange));

    const auto priorClearDataTargets =
        CLEAR_DATA_TARGETS;
    CLEAR_DATA_TARGETS = {"Unitary"};
    EXPECT_TRUE(
        ShouldInvalidateDataCache(
            "Channel",
            persistentMixture().GetChannelIdentifier()));
    CLEAR_DATA_TARGETS = priorClearDataTargets;
}

////////////////////////////////////////////////////////////
/// @brief Probability variants reuse one persisted axis ensemble and produce exact branch masses.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, RandomAxesAreSharedAcrossProbabilityVariants) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimMixedUnitarySharedAxes");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-6, 1e-2, 5};
    const std::size_t componentCount = 5;
    const std::size_t seedIndex = 73002;
    NonunitaryWithUnitaryKraus uniformChannel(
        "5|73002",
        noiseRange);
    NonunitaryWithUnitaryKraus weightedChannel(
        "5|73002|0.9",
        noiseRange);

    const std::filesystem::path seedFile =
        GetChannelDir() /
        ConstructParameterizedIdentifier(
            "NonunitaryWithUnitaryKraus",
            std::to_string(componentCount) + "|" +
                std::to_string(seedIndex),
            "()",
            true) /
        "RandomAxes.bin";
    ASSERT_TRUE(std::filesystem::exists(seedFile));
    const std::vector<char> originalSeed =
        ReadBinaryFile(seedFile);

    ChannelBase& uniformBase = uniformChannel;
    ChannelBase& weightedBase = weightedChannel;
    const auto uniformKraus =
        uniformBase.GenerateKrausOperators(0.2, 1);
    const auto weightedKraus =
        weightedBase.GenerateKrausOperators(0.2, 1);
    ASSERT_EQ(uniformKraus.size(), componentCount);
    ASSERT_EQ(weightedKraus.size(), componentCount);

    for (std::size_t index = 0; index < componentCount; ++index) {
        const double expectedUniformProbability = 0.2;
        const double expectedWeightedProbability =
            index == 0 ? 0.9 : 0.025;
        const double uniformProbability =
            (uniformKraus[index].adjoint() * uniformKraus[index])
                .trace().real() / 2.0;
        const double weightedProbability =
            (weightedKraus[index].adjoint() * weightedKraus[index])
                .trace().real() / 2.0;
        EXPECT_NEAR(
            uniformProbability,
            expectedUniformProbability,
            1e-12);
        EXPECT_NEAR(
            weightedProbability,
            expectedWeightedProbability,
            1e-12);

        const Eigen::MatrixXcd uniformUnitary =
            uniformKraus[index] /
            std::sqrt(expectedUniformProbability);
        const Eigen::MatrixXcd weightedUnitary =
            weightedKraus[index] /
            std::sqrt(expectedWeightedProbability);
        EXPECT_TRUE(
            uniformUnitary.isApprox(weightedUnitary, 1e-12));
    }

    NonunitaryWithUnitaryKraus reloadedChannel(
        "5|73002|0.99",
        noiseRange);
    EXPECT_EQ(
        ReadBinaryFile(seedFile),
        originalSeed);
    ChannelBase& reloadedBase = reloadedChannel;
    const auto reloadedKraus =
        reloadedBase.GenerateKrausOperators(0.2, 1);
    ASSERT_EQ(reloadedKraus.size(), componentCount);
    EXPECT_TRUE(
        (reloadedKraus.front() / std::sqrt(0.99))
            .isApprox(
                uniformKraus.front() /
                    std::sqrt(0.2),
                1e-12));
}

////////////////////////////////////////////////////////////
/// @brief Random-unitary endpoint and CPTP properties hold for one- and two-qubit maps.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, RandomUnitaryKrausMapsAreCptpAtAllProbabilityEndpoints) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimMixedUnitaryCptp");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-6, 1e-2, 5};

    for (const std::string& args :
         {std::string("2|73003|0"),
          std::string("2|73003"),
          std::string("2|73003|0.9"),
          std::string("2|73003|0.99"),
          std::string("2|73003|1")}) {
        NonunitaryWithUnitaryKraus channel(args, noiseRange);
        ChannelBase& channelBase = channel;
        for (const std::size_t numQubits :
             {std::size_t{1}, std::size_t{2}}) {
            const auto krausOperators =
                channelBase.GenerateKrausOperators(0.35, numQubits);
            ExpectKrausCompletenessIdentity(
                krausOperators,
                args + " " + std::to_string(numQubits) + "Q",
                1e-10);
            for (const Eigen::MatrixXcd& krausOperator : krausOperators) {
                EXPECT_TRUE(krausOperator.allFinite());
                EXPECT_EQ(
                    krausOperator.rows(),
                    Eigen::Index{1} << numQubits);
                EXPECT_EQ(
                    krausOperator.cols(),
                    Eigen::Index{1} << numQubits);
            }
            if (args.ends_with("|0") ||
                args.ends_with("|1")) {
                EXPECT_EQ(krausOperators.size(), 1u);
                EXPECT_TRUE(
                    (krausOperators.front().adjoint() *
                     krausOperators.front())
                        .isApprox(
                            Eigen::MatrixXcd::Identity(
                                Eigen::Index{1} << numQubits,
                                Eigen::Index{1} << numQubits),
                            1e-12));
            }
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Direct and independent one-qubit WRST/AVG calculations agree and round-trip through the channel API.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, OneQubitDirectMetricVerification) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimMixedUnitaryOneQMetrics");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-8, 1e-1, 9};

    for (const std::string& args :
         {std::string("2|73004|0"),
          std::string("2|73004"),
          std::string("3|73005|0.9"),
          std::string("5|73006|0.99"),
          std::string("2|73004|1")}) {
        NonunitaryWithUnitaryKraus channel(args, noiseRange);
        ChannelBase& channelBase = channel;
        for (const double angle : {1e-4, 0.01, 0.1, 0.5, 1.0}) {
            const auto rawKraus =
                channelBase.GenerateKrausOperators(angle, 1);
            const double directWrst =
                CalculateChannelInfidelity(rawKraus);
            const double independentWrst =
                IndependentOneQubitWrst(rawKraus);
            const double directAverage =
                CalculateAverageChannelInfidelity(rawKraus);
            const double independentAverage =
                IndependentAverageInfidelity(rawKraus);
            EXPECT_NEAR(
                directWrst,
                independentWrst,
                std::max(2e-8, directWrst * 2e-3));
            EXPECT_NEAR(
                directAverage,
                independentAverage,
                1e-12);

            const double recoveredAngle =
                channel.GetStrength(directWrst, 1);
            const auto recoveredKraus =
                channelBase.GenerateKrausOperators(
                    recoveredAngle,
                    1);
            EXPECT_NEAR(
                CalculateChannelInfidelity(recoveredKraus),
                directWrst,
                std::max(1e-10, directWrst * 1e-3));

            const double resolvedWrst =
                channel.ResolveChannelInfidelity(
                    directAverage,
                    1,
                    "ChannelInfidelity(AVG)");
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    channel.GetKrausOperators(
                        resolvedWrst,
                        1)),
                directAverage,
                std::max(1e-10, directAverage * 1e-3));
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Direct and independent two-qubit WRST/AVG calculations agree for correlated-axis maps.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, TwoQubitDirectMetricVerification) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimMixedUnitaryTwoQMetrics");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-8, 1e-1, 7};
    for (const std::string& args :
         {std::string("2|73007|0"),
          std::string("3|73008"),
          std::string("3|73009|0.9"),
          std::string("5|73010|0.99"),
          std::string("2|73011|1")}) {
        NonunitaryWithUnitaryKraus channel(
            args,
            noiseRange);
        ChannelBase& channelBase = channel;
        for (const double angle : {1e-4, 0.1, 1.0}) {
            const auto rawKraus =
                channelBase.GenerateKrausOperators(angle, 2);
            const double directWrst =
                CalculateChannelInfidelity(rawKraus);
            const double independentWrst =
                IndependentTwoQubitWrst(rawKraus);
            const double directAverage =
                CalculateAverageChannelInfidelity(rawKraus);
            EXPECT_NEAR(
                directWrst,
                independentWrst,
                std::max(2e-6, directWrst * 2e-2));
            EXPECT_NEAR(
                directAverage,
                IndependentAverageInfidelity(rawKraus),
                1e-12);

            const double recoveredAngle =
                channel.GetStrength(directWrst, 2);
            const auto recoveredKraus =
                channelBase.GenerateKrausOperators(
                    recoveredAngle,
                    2);
            EXPECT_NEAR(
                CalculateChannelInfidelity(recoveredKraus),
                directWrst,
                std::max(1e-10, directWrst * 1e-3));
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Mixture Kraus/PTM construction matches a direct weighted sum at common verified child WRST.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, MixtureMatchesDirectWeightedChildChannels) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimChannelMixtureDirectConstruction");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-8, 1e-1, 9};
    Mixture mixture(
        "2|Depolarizing|1|Unitary(Z)",
        noiseRange);
    Depolarizing depolarizing(
        "",
        noiseRange);
    Unitary unitary(
        "Z",
        noiseRange);
    ChannelBase& mixtureBase = mixture;

    for (const std::size_t numQubits :
         {std::size_t{1}, std::size_t{2}}) {
        const double commonChildWrst = 1e-3;
        const auto depolarizingKraus =
            depolarizing.GetKrausOperators(
                commonChildWrst,
                numQubits);
        const auto unitaryKraus =
            unitary.GetKrausOperators(
                commonChildWrst,
                numQubits);
        EXPECT_NEAR(
            CalculateChannelInfidelity(depolarizingKraus),
            commonChildWrst,
            5e-6);
        EXPECT_NEAR(
            CalculateChannelInfidelity(unitaryKraus),
            commonChildWrst,
            5e-6);

        const auto mixtureKraus =
            mixtureBase.GenerateKrausOperators(
                commonChildWrst,
                numQubits);
        ExpectKrausCompletenessIdentity(
            mixtureKraus,
            "Mixture direct construction",
            1e-10);
        const Eigen::MatrixXd expectedPtm =
            (2.0 / 3.0) *
                ComputePauliTransferMatrix(depolarizingKraus) +
            (1.0 / 3.0) *
                ComputePauliTransferMatrix(unitaryKraus);
        const Eigen::MatrixXd actualPtm =
            ComputePauliTransferMatrix(mixtureKraus);
        EXPECT_TRUE(actualPtm.isApprox(expectedPtm, 1e-10));

        const double directAverage =
            CalculateAverageChannelInfidelity(mixtureKraus);
        EXPECT_NEAR(
            directAverage,
            IndependentAverageInfidelity(mixtureKraus),
            1e-12);
        const double directWrst =
            CalculateChannelInfidelity(mixtureKraus);
        const double independentWrst = numQubits == 1
            ? IndependentOneQubitWrst(mixtureKraus)
            : IndependentTwoQubitWrst(mixtureKraus);
        EXPECT_NEAR(
            directWrst,
            independentWrst,
            numQubits == 1
                ? std::max(2e-8, directWrst * 2e-3)
                : std::max(2e-6, directWrst * 2e-2));

        const double recoveredCommonWrst =
            mixture.GetStrength(directWrst, numQubits);
        const auto recoveredMixtureKraus =
            mixtureBase.GenerateKrausOperators(
                recoveredCommonWrst,
                numQubits);
        EXPECT_NEAR(
            CalculateChannelInfidelity(recoveredMixtureKraus),
            directWrst,
            std::max(1e-10, directWrst * 1e-3));

        const double resolvedWrst =
            mixture.ResolveChannelInfidelity(
                directAverage,
                numQubits,
                "ChannelInfidelity(AVG)");
        EXPECT_NEAR(
            CalculateAverageChannelInfidelity(
                mixture.GetKrausOperators(
                    resolvedWrst,
                    numQubits)),
            directAverage,
            std::max(1e-10, directAverage * 1e-3));
    }
}

////////////////////////////////////////////////////////////
/// @brief Nested mixtures and QuEST Kraus conversion remain CPTP and nonunitary-classified.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, NestedMixtureAndBackendIntegration) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimNestedChannelMixture");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-6, 1e-2, 5};
    const std::string noiseIdentifier =
        "Mixture(1|AmplitudeDamping|1|Mixture(1|Depolarizing|1|NonunitaryWithUnitaryKraus(2|73008|0.9)))[GateLevel]";
    Noise noise(
        noiseIdentifier,
        noiseRange,
        "ChannelInfidelity(WRST)");
    ASSERT_TRUE(noise.ContainsNonunitaryEffects());
    ASSERT_EQ(noise.GetChannelCount(), 1u);

    const ChannelBase& channel = noise.GetChannel(0)();
    for (const std::size_t numQubits :
         {std::size_t{1}, std::size_t{2}}) {
        const auto krausOperators =
            channel.GetKrausOperators(1e-3, numQubits);
        ExpectKrausCompletenessIdentity(
            krausOperators,
            "Nested mixture",
            1e-10);
        EXPECT_NO_THROW(
            (void)channel.GetQuestKrausMap(
                1e-3,
                numQubits));
    }
}

////////////////////////////////////////////////////////////
/// @brief Direct metrics remain authoritative for damping, two-unitary, and nested mixtures.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, MixtureMetricVerificationAcrossComponentFamilies) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimChannelMixtureMetricFamilies");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-8, 1e-1, 7};
    const std::vector<std::string> identifiers = {
        "Mixture(1|AmplitudeDamping|1|Unitary(Z))",
        "Mixture(1|Unitary(X)|1|Unitary(Z))",
        "Mixture(1|Unitary(Y)|1|Mixture(1|Depolarizing|1|NonunitaryWithUnitaryKraus(2|73012|0.9)))"};

    for (const std::string& identifier : identifiers) {
        Channel mixture(identifier, noiseRange);
        for (const std::size_t numQubits :
             {std::size_t{1}, std::size_t{2}}) {
            const double requestedWrst = 1e-3;
            const auto krausOperators =
                mixture().GetKrausOperators(
                    requestedWrst,
                    numQubits);
            ExpectKrausCompletenessIdentity(
                krausOperators,
                identifier,
                1e-10);
            const double directWrst =
                CalculateChannelInfidelity(krausOperators);
            const double directAverage =
                CalculateAverageChannelInfidelity(krausOperators);
            const double independentWrst = numQubits == 1
                ? IndependentOneQubitWrst(krausOperators)
                : IndependentTwoQubitWrst(krausOperators);
            EXPECT_NEAR(
                directWrst,
                independentWrst,
                numQubits == 1
                    ? std::max(2e-8, directWrst * 2e-3)
                    : std::max(2e-6, directWrst * 2e-2));
            EXPECT_NEAR(
                directAverage,
                IndependentAverageInfidelity(krausOperators),
                1e-12);

            const double recoveredCommonWrst =
                mixture().GetStrength(
                    directWrst,
                    numQubits);
            const auto regeneratedKraus =
                mixture().GenerateKrausOperators(
                    recoveredCommonWrst,
                    numQubits);
            EXPECT_NEAR(
                CalculateChannelInfidelity(regeneratedKraus),
                directWrst,
                std::max(1e-10, directWrst * 1e-3));

            const double resolvedWrst =
                mixture().ResolveChannelInfidelity(
                    directAverage,
                    numQubits,
                    "ChannelInfidelity(AVG)");
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    mixture().GetKrausOperators(
                        resolvedWrst,
                        numQubits)),
                directAverage,
                std::max(1e-10, directAverage * 1e-3));
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Composition identifiers preserve order, normalize ratios, and reject malformed inputs.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, CompositionNormalizationFactoryAndClone) {
    const std::string canonicalComposition =
        "2|AmplitudeDamping|1|Unitary(Z)";
    EXPECT_EQ(
        Composition::NormalizeArgumentFormat(
            " 4 | AmplitudeDamping | 2 | Unitary(z) "),
        canonicalComposition);
    EXPECT_EQ(
        Composition::NormalizeArgumentFormat(
            "0.2|AmplitudeDamping|0.1|Unitary(Z)"),
        canonicalComposition);
    EXPECT_EQ(
        Composition::NormalizeArgumentFormat(
            "1|Unitary(Z)|2|AmplitudeDamping"),
        "1|Unitary(Z)|2|AmplitudeDamping");
    EXPECT_EQ(
        Composition::NormalizeArgumentFormat(
            "1|Unitary(Z)|1|Unitary(Z)"),
        "1|Unitary(Z)|1|Unitary(Z)");
    EXPECT_NE(
        Composition::NormalizeArgumentFormat(
            "2|AmplitudeDamping|1|Unitary(Z)"),
        Composition::NormalizeArgumentFormat(
            "1|Unitary(Z)|2|AmplitudeDamping"));

    EXPECT_NO_THROW(
        (void)Channel::ConstructChannelIdentifier(
            "Composition(1|Composition(2|Unitary(X)|1|Unitary(Z))|1|Mixture(1|AmplitudeDamping|1|Depolarizing))"));

    for (const std::string& invalidArgs : {
             std::string(""),
             std::string("1|AmplitudeDamping"),
             std::string("1|AmplitudeDamping|1"),
             std::string("0|AmplitudeDamping|1|Unitary(Z)"),
             std::string("-1|AmplitudeDamping|1|Unitary(Z)"),
             std::string("nan|AmplitudeDamping|1|Unitary(Z)"),
             std::string("inf|AmplitudeDamping|1|Unitary(Z)"),
             std::string("1,AmplitudeDamping,1,Unitary(Z)"),
             std::string("1|UnknownChannel|1|Unitary(Z)"),
             std::string("1|AmplitudeDamping|1|Unitary(Z")}) {
        EXPECT_THROW(
            Composition::NormalizeArgumentFormat(invalidArgs),
            std::invalid_argument)
            << invalidArgs;
    }

    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimCompositionFactory");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-6, 1e-1, 7};
    Channel composition(
        "Composition(4|AmplitudeDamping|2|Unitary(z))",
        noiseRange);
    EXPECT_EQ(
        composition().GetChannelIdentifier(),
        "Composition(" + canonicalComposition + ")");
    EXPECT_EQ(
        composition().Clone()->GetChannelIdentifier(),
        composition().GetChannelIdentifier());
    const std::string filesystemIdentifier =
        Channel::ConstructChannelIdentifier(
            composition().GetChannelIdentifier(),
            true);
    EXPECT_EQ(
        filesystemIdentifier.find_first_of("()|"),
        std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief One- and two-qubit compositions match direct ordered PTM and state evolution.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, CompositionMatchesOrderedChildChannels) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimCompositionDirectConstruction");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-8, 1e-1, 9};
    Composition composition(
        "2|AmplitudeDamping|1|Unitary(X)",
        noiseRange);
    AmplitudeDamping amplitudeDamping(
        "",
        noiseRange);
    Unitary unitaryX(
        "X",
        noiseRange);
    ChannelBase& compositionBase = composition;
    constexpr double latentStrength = 1e-3;

    for (const std::size_t numQubits :
         {std::size_t{1}, std::size_t{2}}) {
        const auto dampingKraus =
            amplitudeDamping.GetKrausOperators(
                2.0 * latentStrength,
                numQubits);
        const auto unitaryKraus =
            unitaryX.GetKrausOperators(
                latentStrength,
                numQubits);
        EXPECT_NEAR(
            CalculateChannelInfidelity(dampingKraus),
            2.0 * latentStrength,
            2e-6);
        EXPECT_NEAR(
            CalculateChannelInfidelity(unitaryKraus),
            latentStrength,
            1e-6);

        const auto composedKraus =
            compositionBase.GenerateKrausOperators(
                latentStrength,
                numQubits);
        ExpectKrausCompletenessIdentity(
            composedKraus,
            "Composition direct construction",
            1e-10);
        const Eigen::MatrixXd expectedPtm =
            ComputePauliTransferMatrix(dampingKraus) *
            ComputePauliTransferMatrix(unitaryKraus);
        const Eigen::MatrixXd actualPtm =
            ComputePauliTransferMatrix(composedKraus);
        EXPECT_TRUE(actualPtm.isApprox(expectedPtm, 1e-9));

        const Eigen::MatrixXcd choi =
            ConstructChoiFromKraus(composedKraus);
        const Eigen::MatrixXcd hermitianChoi =
            0.5 * (choi + choi.adjoint());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd>
            choiSolver(hermitianChoi);
        ASSERT_EQ(
            choiSolver.info(),
            Eigen::Success);
        EXPECT_GE(
            choiSolver.eigenvalues().minCoeff(),
            -1e-10);

        const Eigen::Index dimension =
            static_cast<Eigen::Index>(
                std::size_t{1} << numQubits);
        Eigen::VectorXcd state =
            Eigen::VectorXcd::Zero(dimension);
        state(dimension - 1) = 1.0;
        const Eigen::MatrixXcd rho =
            state * state.adjoint();
        const Eigen::MatrixXcd expectedState =
            ApplyChannel(
                dampingKraus,
                ApplyChannel(unitaryKraus, rho));
        const Eigen::MatrixXcd actualState =
            ApplyChannel(composedKraus, rho);
        EXPECT_TRUE(actualState.isApprox(expectedState, 1e-9));

        const double finalWrst =
            CalculateChannelInfidelity(composedKraus);
        const double finalAverage =
            CalculateAverageChannelInfidelity(composedKraus);
        const double independentWrst = numQubits == 1
            ? IndependentOneQubitWrst(composedKraus)
            : IndependentTwoQubitWrst(composedKraus);
        EXPECT_NEAR(
            finalWrst,
            independentWrst,
            numQubits == 1
                ? std::max(2e-8, finalWrst * 2e-3)
                : std::max(2e-6, finalWrst * 2e-2));
        EXPECT_NEAR(
            finalAverage,
            IndependentAverageInfidelity(composedKraus),
            1e-12);

        const auto calibratedKraus =
            composition.GetKrausOperators(
                finalWrst,
                numQubits);
        EXPECT_NEAR(
            CalculateChannelInfidelity(calibratedKraus),
            finalWrst,
            std::max(1e-10, finalWrst * 1e-3));
        const double resolvedWrst =
            composition.ResolveChannelInfidelity(
                finalAverage,
                numQubits,
                "ChannelInfidelity(AVG)");
        EXPECT_NEAR(
            CalculateAverageChannelInfidelity(
                composition.GetKrausOperators(
                    resolvedWrst,
                    numQubits)),
            finalAverage,
            std::max(1e-10, finalAverage * 1e-3));
    }
}

////////////////////////////////////////////////////////////
/// @brief Composition order is noncommutative and unitary products retain one Kraus operator.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, CompositionOrderUnitaryClassificationAndFirstCrossing) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimCompositionUnitaryOrder");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-6, 1e-1, 9};
    Composition zxComposition(
        "1|Unitary(Z)|1|Unitary(X)",
        noiseRange);
    Composition xzComposition(
        "1|Unitary(X)|1|Unitary(Z)",
        noiseRange);
    ChannelBase& zxBase = zxComposition;
    ChannelBase& xzBase = xzComposition;
    constexpr double latentStrength = 1e-2;

    ASSERT_TRUE(zxComposition.IsUnitary());
    ASSERT_TRUE(xzComposition.IsUnitary());
    const auto zxKraus =
        zxBase.GenerateKrausOperators(
            latentStrength,
            1);
    const auto xzKraus =
        xzBase.GenerateKrausOperators(
            latentStrength,
            1);
    ASSERT_EQ(zxKraus.size(), 1u);
    ASSERT_EQ(xzKraus.size(), 1u);

    Unitary unitaryZ("Z", noiseRange);
    Unitary unitaryX("X", noiseRange);
    const Eigen::MatrixXcd expectedZx =
        unitaryZ.GetKrausOperators(latentStrength, 1).front() *
        unitaryX.GetKrausOperators(latentStrength, 1).front();
    EXPECT_TRUE(zxKraus.front().isApprox(expectedZx, 1e-10));
    EXPECT_FALSE(
        ComputePauliTransferMatrix(zxKraus).isApprox(
            ComputePauliTransferMatrix(xzKraus),
            1e-8));

    constexpr double targetWrst = 5e-2;
    const double resolvedStrength =
        zxComposition.GetStrength(
            targetWrst,
            1);
    const auto resolvedKraus =
        zxBase.GenerateKrausOperators(
            resolvedStrength,
            1);
    EXPECT_NEAR(
        CalculateChannelInfidelity(resolvedKraus),
        targetWrst,
        targetWrst * 1e-3);
    for (std::size_t probeIndex = 1;
         probeIndex < 128;
         ++probeIndex) {
        const double probeStrength =
            resolvedStrength *
            static_cast<double>(probeIndex) / 128.0;
        const double probeMetric =
            CalculateChannelInfidelity(
                zxBase.GenerateKrausOperators(
                    probeStrength,
                    1));
        EXPECT_LT(
            probeMetric,
            targetWrst + targetWrst * 1e-3);
    }
}

////////////////////////////////////////////////////////////
/// @brief Composition integrates with direct simulators and inherited decompositions.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, CompositionBackendDecompositionAndNestedIntegration) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimCompositionBackends");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-3, 1e-3, 1};
    Noise unitaryNoise(
        "Composition(1|Unitary(Z)|1|Unitary(X))[CircuitLevel]",
        noiseRange,
        "ChannelInfidelity(WRST)");
    Noise nonunitaryNoise(
        "Composition(2|AmplitudeDamping|1|Unitary(Z))[CircuitLevel]",
        noiseRange,
        "ChannelInfidelity(WRST)");
    EXPECT_FALSE(unitaryNoise.ContainsNonunitaryEffects());
    EXPECT_TRUE(nonunitaryNoise.ContainsNonunitaryEffects());
    EXPECT_NO_THROW(
        (void)unitaryNoise.GetChannel(0)().GetQuestCompMatr(
            1e-3,
            1));
    EXPECT_NO_THROW(
        (void)nonunitaryNoise.GetChannel(0)().GetQuestKrausMap(
            1e-3,
            1));

    const auto quasiDistribution =
        nonunitaryNoise.GetChannel(0)().GetQuasiDistribution(
            1e-3,
            1);
    const auto samplingDistribution =
        nonunitaryNoise.GetChannel(0)().GetSamplingDistribution(
            1e-3,
            1);
    EXPECT_FALSE(quasiDistribution.empty());
    EXPECT_FALSE(samplingDistribution.empty());
    EXPECT_NO_THROW(
        (void)nonunitaryNoise.GetChannel(0)().GetQuasiDistribution(
            1e-3,
            1,
            0.05));

    Channel nestedMixture(
        "Mixture(1|Composition(2|AmplitudeDamping|1|Unitary(Z))|1|Depolarizing)",
        noiseRange);
    Channel twirledComposition(
        "PauliTwirling(Composition(1|Unitary(Z)|1|Unitary(X)))",
        noiseRange);
    EXPECT_NO_THROW(
        (void)nestedMixture().GetKrausOperators(
            1e-3,
            1));
    EXPECT_NO_THROW(
        (void)twirledComposition().GetKrausOperators(
            1e-3,
            1));

    const CircuitLayout layout = {
        {{"H", {{0}}}}};
    const std::unordered_map<std::string, CircuitLayout>
        circuitLayouts = {
            {"CompositionBackend", layout}};
    const std::unordered_map<
        PauliEigenstate,
        std::vector<std::pair<PauliOperator, std::string>>>
        initObs = {
            {PauliEigenstate{},
             {{PauliOperator{false, {{{0}, 'Z'}}},
               "CompositionBackend"}}}};

    for (const std::pair<std::string, std::string>& backendCase : {
             std::pair<std::string, std::string>{
                 "StateVector",
                 "Composition(1|Unitary(Z)|1|Unitary(X))[CircuitLevel]"},
             std::pair<std::string, std::string>{
                 "DensityMatrix",
                 "Composition(2|AmplitudeDamping|1|Unitary(Z))[CircuitLevel]"}}) {
        Noise backendNoise(
            backendCase.second,
            noiseRange,
            "ChannelInfidelity(WRST)");
        Encoding encoding(
            "None",
            backendCase.first);
        encoding().Initialize(
            circuitLayouts,
            initObs,
            backendNoise,
            false,
            false,
            backendCase.first);
        backendNoise.localization().Initialize(
            encoding,
            backendNoise);
        backendNoise.localization().UpdateNoiseParameter(
            1e-3,
            0);
        backendNoise.localization().ConstructNoiseMap(
            encoding,
            backendNoise);
        Simulator simulator(
            backendCase.first,
            1,
            std::mt19937(76001U));
        EXPECT_NO_THROW(
            simulator().Evolve(
                {layout},
                {},
                backendNoise));
    }

    Noise rejectedNoise(
        "Composition(2|AmplitudeDamping|1|Unitary(Z))[CircuitLevel]",
        noiseRange,
        "ChannelInfidelity(WRST)");
    Encoding rejectedEncoding(
        "None",
        "StateVector");
    rejectedEncoding().Initialize(
        circuitLayouts,
        initObs,
        rejectedNoise,
        false,
        false,
        "StateVector");
    rejectedNoise.localization().Initialize(
        rejectedEncoding,
        rejectedNoise);
    rejectedNoise.localization().UpdateNoiseParameter(
        1e-3,
        0);
    rejectedNoise.localization().ConstructNoiseMap(
        rejectedEncoding,
        rejectedNoise);
    Simulator rejectedSimulator(
        "StateVector",
        1,
        std::mt19937(76002U));
    EXPECT_THROW(
        rejectedSimulator().Evolve(
            {layout},
            {},
            rejectedNoise),
        std::runtime_error);
}

////////////////////////////////////////////////////////////
/// @brief Final direct metrics are calibrated across representative composition families.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, CompositionMetricVerificationAcrossComponentFamilies) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimCompositionMetricFamilies");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-6, 1e-1, 7};
    const std::vector<std::pair<std::string, bool>> cases = {
        {"Composition(2|AmplitudeDamping|1|Unitary(Z))", false},
        {"Composition(1|Depolarizing|2|Unitary(Z))", false},
        {"Composition(1|Nonunitary(2|0)|1|Unitary(Z))", false},
        {"Composition(1|Unitary(Z)|1|Unitary(X))", true},
        {"Composition(1|Mixture(1|AmplitudeDamping|1|Depolarizing)|1|Unitary(Y))", false}};

    constexpr double requestedWrst = 1e-3;
    for (const auto& [identifier, expectedUnitary] : cases) {
        Channel composition(identifier, noiseRange);
        EXPECT_EQ(
            composition().IsUnitary(),
            expectedUnitary)
            << identifier;
        for (const std::size_t numQubits :
             {std::size_t{1}, std::size_t{2}}) {
            const auto krausOperators =
                composition().GetKrausOperators(
                    requestedWrst,
                    numQubits);
            ExpectKrausCompletenessIdentity(
                krausOperators,
                identifier,
                1e-10);
            const double directWrst =
                CalculateChannelInfidelity(krausOperators);
            const double directAverage =
                CalculateAverageChannelInfidelity(krausOperators);
            EXPECT_NEAR(
                directWrst,
                requestedWrst,
                std::max(1e-10, requestedWrst * 1e-3));
            EXPECT_NEAR(
                directAverage,
                IndependentAverageInfidelity(krausOperators),
                1e-12);
            const double independentWrst = numQubits == 1
                ? IndependentOneQubitWrst(krausOperators)
                : IndependentTwoQubitWrst(krausOperators);
            EXPECT_NEAR(
                directWrst,
                independentWrst,
                numQubits == 1
                    ? std::max(2e-8, directWrst * 2e-3)
                    : std::max(2e-6, directWrst * 2e-2));
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Diluted-unitary identifiers normalize locally and register through the channel factory.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryArgumentNormalizationAndFactoryRegistration) {
    EXPECT_EQ(
        NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat(" 2 | 03 "),
        "2|3");
    EXPECT_EQ(
        NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|PI/2"),
        "2|3");
    EXPECT_EQ(
        NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|0.5pi"),
        "2|3");
    EXPECT_EQ(
        NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|1.5707963267948966"),
        "2|3");
    EXPECT_EQ(
        NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|PI/4"),
        "2|3|0.7853981633974483");
    EXPECT_EQ(
        NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat("2|3|2PI/3"),
        "2|3|2.0943951023931953");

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
        EXPECT_THROW(
            NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat(invalidArgs),
            std::invalid_argument)
            << invalidArgs;
    }

    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimDilutedUnitaryFactory");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-8, 1e-2, 7};
    Channel channel(
        "NonunitaryWithDilutedUnitaryKraus(3|74001|PI/4)",
        noiseRange);
    EXPECT_EQ(
        channel().GetChannelIdentifier(),
        "NonunitaryWithDilutedUnitaryKraus(3|74001|0.7853981633974483)");
    EXPECT_EQ(
        channel().Clone()->GetChannelIdentifier(),
        channel().GetChannelIdentifier());

    Channel nestedMixture(
        "Mixture(1|Depolarizing|1|NonunitaryWithDilutedUnitaryKraus(3|74001|PI/4))",
        noiseRange);
    EXPECT_NE(
        nestedMixture().GetChannelIdentifier().find(
            "NonunitaryWithDilutedUnitaryKraus(3|74001|0.7853981633974483)"),
        std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief Diluted-unitary theta variants reuse only their own indexed persisted ensemble.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryAxesAreIndexedPersistedAndLocallyInvalidated) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimDilutedUnitaryAxes");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-8, 1e-2, 7};
    const std::string baseArgs = "3|74002";
    NonunitaryWithDilutedUnitaryKraus defaultAngle(
        baseArgs,
        noiseRange);
    const std::filesystem::path seedDirectory =
        GetChannelDir() /
        ConstructParameterizedIdentifier(
            "NonunitaryWithDilutedUnitaryKraus",
            baseArgs,
            "()",
            true);
    const std::filesystem::path seedFile =
        seedDirectory / "RandomAxes.bin";
    ASSERT_TRUE(std::filesystem::exists(seedFile));
    const std::vector<char> originalSeed =
        ReadBinaryFile(seedFile);

    NonunitaryWithDilutedUnitaryKraus quarterTurn(
        "3|74002|PI/4",
        noiseRange);
    EXPECT_EQ(ReadBinaryFile(seedFile), originalSeed);
    ChannelBase& quarterTurnBase = quarterTurn;
    const auto lowGamma =
        quarterTurnBase.GenerateKrausOperators(0.25, 1);
    const auto highGamma =
        quarterTurnBase.GenerateKrausOperators(0.81, 1);
    ASSERT_EQ(lowGamma.size(), 4u);
    ASSERT_EQ(highGamma.size(), 4u);
    for (std::size_t index = 0; index < 3; ++index) {
        EXPECT_TRUE(
            (lowGamma[index] / std::sqrt(0.25))
                .isApprox(
                    highGamma[index] / std::sqrt(0.81),
                    1e-12));
    }

    NonunitaryWithDilutedUnitaryKraus reloaded(
        "3|74002|PI/3",
        noiseRange);
    EXPECT_EQ(ReadBinaryFile(seedFile), originalSeed);

    const std::string otherArgs = "3|74003";
    NonunitaryWithDilutedUnitaryKraus otherIndex(
        otherArgs,
        noiseRange);
    const std::filesystem::path otherSeedFile =
        GetChannelDir() /
        ConstructParameterizedIdentifier(
            "NonunitaryWithDilutedUnitaryKraus",
            otherArgs,
            "()",
            true) /
        "RandomAxes.bin";
    const std::vector<char> otherSeed =
        ReadBinaryFile(otherSeedFile);
    EXPECT_NE(otherSeed, originalSeed);

    const double cachedInfidelity =
        CalculateChannelInfidelity(lowGamma);
    EXPECT_NO_THROW(
        (void)quarterTurn.GetKrausOperators(
            cachedInfidelity,
            1));
    const std::filesystem::path thetaCacheDirectory =
        GetChannelDir() /
        quarterTurn.GetChannelIdentifier(true);
    ASSERT_TRUE(std::filesystem::exists(thetaCacheDirectory));

    const auto priorClearDataTargets =
        CLEAR_DATA_TARGETS;
    CLEAR_DATA_TARGETS = {
        defaultAngle.GetChannelIdentifier()};
    NonunitaryWithDilutedUnitaryKraus regenerated(
        baseArgs,
        noiseRange);
    CLEAR_DATA_TARGETS = priorClearDataTargets;

    EXPECT_NE(ReadBinaryFile(seedFile), originalSeed);
    EXPECT_EQ(ReadBinaryFile(otherSeedFile), otherSeed);
    EXPECT_FALSE(std::filesystem::exists(thetaCacheDirectory));
}

////////////////////////////////////////////////////////////
/// @brief Diluted-unitary endpoint, CPTP, PTM, and fixed-branch properties hold for both arities.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryKrausConstructionMatchesIdentityDilution) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimDilutedUnitaryConstruction");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-8, 1e-2, 7};
    const std::vector<std::string> arguments = {
        "2|74004|PI/8",
        "3|74005|1",
        "5|74006",
        "2|74007|PI"};

    for (const std::string& args : arguments) {
        NonunitaryWithDilutedUnitaryKraus channel(
            args,
            noiseRange);
        ChannelBase& channelBase = channel;
        const std::size_t branchCount =
            static_cast<std::size_t>(std::stoull(args));
        for (const std::size_t numQubits :
             {std::size_t{1}, std::size_t{2}}) {
            const auto fullChannel =
                channelBase.GenerateKrausOperators(
                    1.0,
                    numQubits);
            ASSERT_EQ(fullChannel.size(), branchCount);
            const Eigen::MatrixXd fullPtm =
                ComputePauliTransferMatrix(fullChannel);
            const Eigen::Index ptmDimension =
                Eigen::Index{1} << (2 * numQubits);
            const Eigen::MatrixXd identityPtm =
                Eigen::MatrixXd::Identity(
                    ptmDimension,
                    ptmDimension);

            for (const double gamma :
                 {0.0, 1e-8, 0.1, 0.5, 1.0}) {
                SCOPED_TRACE(
                    "args=" + args +
                    " numQubits=" + std::to_string(numQubits) +
                    " gamma=" + std::to_string(gamma));
                const auto krausOperators =
                    channelBase.GenerateKrausOperators(
                        gamma,
                        numQubits);
                const std::size_t expectedCount = gamma == 0.0
                    ? 1u
                    : gamma == 1.0
                        ? branchCount
                        : branchCount + 1;
                ASSERT_EQ(krausOperators.size(), expectedCount);
                ExpectKrausCompletenessIdentity(
                    krausOperators,
                    args + " gamma=" + std::to_string(gamma),
                    1e-10);
                for (const Eigen::MatrixXcd& krausOperator :
                     krausOperators) {
                    EXPECT_TRUE(krausOperator.allFinite());
                    EXPECT_EQ(krausOperator.rows(),
                              Eigen::Index{1} << numQubits);
                    EXPECT_EQ(krausOperator.cols(),
                              Eigen::Index{1} << numQubits);
                }

                const Eigen::MatrixXd expectedPtm =
                    (1.0 - gamma) * identityPtm +
                    gamma * fullPtm;
                const Eigen::MatrixXd actualPtm =
                    ComputePauliTransferMatrix(krausOperators);
                EXPECT_LE(
                    (actualPtm - expectedPtm)
                        .cwiseAbs()
                        .maxCoeff(),
                    1e-10);
                if (gamma > 0.0) {
                    for (std::size_t index = 0;
                         index < branchCount;
                         ++index) {
                        EXPECT_TRUE(
                            (krausOperators[index] /
                             std::sqrt(gamma))
                                .isApprox(
                                    fullChannel[index],
                                    1e-12));
                    }
                }
            }
        }

        EXPECT_THROW(
            channelBase.GenerateKrausOperators(-0.1, 1),
            std::invalid_argument);
        EXPECT_THROW(
            channelBase.GenerateKrausOperators(1.1, 1),
            std::invalid_argument);
        EXPECT_THROW(
            channelBase.GenerateKrausOperators(0.5, 3),
            std::invalid_argument);
    }
}

////////////////////////////////////////////////////////////
/// @brief Direct WRST/AVG metrics, gamma linearity, and API round trips agree independently.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryDirectMetricsAndResolverRoundTrips) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimDilutedUnitaryMetrics");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-10, 1.0, 13};
    const std::vector<std::pair<std::string, std::size_t>> cases = {
        {"2|74008|PI/8", 1},
        {"3|74009", 1},
        {"3|74010|1", 2},
        {"5|74011|PI", 2}};

    for (const auto& [args, numQubits] : cases) {
        NonunitaryWithDilutedUnitaryKraus channel(
            args,
            noiseRange);
        ChannelBase& channelBase = channel;
        const auto fullKraus =
            channelBase.GenerateKrausOperators(
                1.0,
                numQubits);
        const double independentFullWrst = numQubits == 1
            ? IndependentOneQubitWrst(fullKraus)
            : IndependentTwoQubitWrst(fullKraus);
        const double independentFullAverage =
            IndependentAverageInfidelity(fullKraus);

        for (const double gamma :
             {1e-8, 0.1, 0.5, 1.0}) {
            SCOPED_TRACE(
                "args=" + args +
                " numQubits=" + std::to_string(numQubits) +
                " gamma=" + std::to_string(gamma));
            const auto rawKraus =
                channelBase.GenerateKrausOperators(
                    gamma,
                    numQubits);
            const double directWrst =
                CalculateChannelInfidelity(rawKraus);
            const double independentWrst = numQubits == 1
                ? IndependentOneQubitWrst(rawKraus)
                : IndependentTwoQubitWrst(rawKraus);
            const double directAverage =
                CalculateAverageChannelInfidelity(rawKraus);
            const double independentAverage =
                IndependentAverageInfidelity(rawKraus);
            const double wrstTolerance = numQubits == 1
                ? std::max(2e-8, directWrst * 2e-3)
                : std::max(2e-6, directWrst * 2e-2);

            EXPECT_NEAR(
                directWrst,
                independentWrst,
                wrstTolerance);
            EXPECT_NEAR(
                directAverage,
                independentAverage,
                1e-12);
            EXPECT_NEAR(
                independentWrst,
                gamma * independentFullWrst,
                numQubits == 1 ? 2e-8 : 2e-6);
            EXPECT_NEAR(
                independentAverage,
                gamma * independentFullAverage,
                1e-12);

            const double recoveredGamma =
                channel.GetStrength(
                    directWrst,
                    numQubits);
            const auto recoveredKraus =
                channelBase.GenerateKrausOperators(
                    recoveredGamma,
                    numQubits);
            EXPECT_NEAR(
                CalculateChannelInfidelity(recoveredKraus),
                directWrst,
                std::max(1e-10, directWrst * 1e-3));

            const double resolvedWrst =
                channel.ResolveChannelInfidelity(
                    directAverage,
                    numQubits,
                    "ChannelInfidelity(AVG)");
            EXPECT_NEAR(
                CalculateAverageChannelInfidelity(
                    channel.GetKrausOperators(
                        resolvedWrst,
                        numQubits)),
                directAverage,
                std::max(1e-10, directAverage * 1e-3));
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Fixed one- and two-qubit channel maps agree with independent WRST evaluation.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, FixedChannelCorpusMatchesIndependentWrst) {
    const Eigen::MatrixXcd identity1 = Eigen::MatrixXcd::Identity(2, 2);
    const Eigen::MatrixXcd pauliX =
        (Eigen::MatrixXcd(2, 2) << 0.0, 1.0, 1.0, 0.0).finished();
    const Eigen::MatrixXcd pauliY =
        (Eigen::MatrixXcd(2, 2) <<
            0.0, std::complex<double>(0.0, -1.0),
            std::complex<double>(0.0, 1.0), 0.0).finished();
    const Eigen::MatrixXcd pauliZ =
        (Eigen::MatrixXcd(2, 2) << 1.0, 0.0, 0.0, -1.0).finished();
    const Eigen::MatrixXcd identity2 = Eigen::MatrixXcd::Identity(4, 4);

    const auto BuildRotation = [](
                                   const Eigen::MatrixXcd& generator,
                                   double angle) {
        return std::cos(angle / 2.0) *
                   Eigen::MatrixXcd::Identity(
                       generator.rows(),
                       generator.cols()) -
               std::complex<double>(0.0, 1.0) *
                   std::sin(angle / 2.0) * generator;
    };

    const Eigen::MatrixXcd oneQubitAxis =
        (pauliX + 2.0 * pauliY + 3.0 * pauliZ) /
        std::sqrt(14.0);
    const Eigen::MatrixXcd correlatedXX =
        Eigen::kroneckerProduct(pauliX, pauliX).eval();
    const Eigen::MatrixXcd correlatedYZ =
        Eigen::kroneckerProduct(pauliY, pauliZ).eval();

    const double damping = 0.1;
    const std::vector<Eigen::MatrixXcd> amplitudeDamping = {
        (Eigen::MatrixXcd(2, 2) <<
            1.0, 0.0,
            0.0, std::sqrt(1.0 - damping)).finished(),
        (Eigen::MatrixXcd(2, 2) <<
            0.0, std::sqrt(damping),
            0.0, 0.0).finished()};
    const std::vector<Eigen::MatrixXcd> twoQubitAmplitudeDamping =
        ExtendChannel(amplitudeDamping, 2);

    std::vector<Eigen::MatrixXcd> dampedUnitaryMixture;
    for (const Eigen::MatrixXcd& krausOperator :
         twoQubitAmplitudeDamping) {
        dampedUnitaryMixture.push_back(
            std::sqrt(0.7) * krausOperator);
    }
    dampedUnitaryMixture.push_back(
        std::sqrt(0.3) *
        BuildRotation(correlatedYZ, 0.4));

    const std::vector<std::pair<
        std::string,
        std::vector<Eigen::MatrixXcd>>> cases = {
        {"one_qubit_unitary", {BuildRotation(oneQubitAxis, 0.3)}},
        {"one_qubit_depolarizing",
         {std::sqrt(0.9) * identity1,
          std::sqrt(0.1 / 3.0) * pauliX,
          std::sqrt(0.1 / 3.0) * pauliY,
          std::sqrt(0.1 / 3.0) * pauliZ}},
        {"one_qubit_amplitude_damping", amplitudeDamping},
        {"two_qubit_correlated_unitary",
         {BuildRotation(correlatedXX, 0.3)}},
        {"two_qubit_amplitude_damping", twoQubitAmplitudeDamping},
        {"two_qubit_random_unitary",
         {std::sqrt(0.7) * BuildRotation(correlatedXX, 0.7),
          std::sqrt(0.3) * BuildRotation(correlatedYZ, 0.2)}},
        {"two_qubit_diluted_unitary",
         {std::sqrt(0.9) * identity2,
          std::sqrt(0.05) * BuildRotation(correlatedXX, M_PI),
          std::sqrt(0.05) * BuildRotation(correlatedYZ, M_PI / 2.0)}},
        {"two_qubit_damped_unitary_mixture", dampedUnitaryMixture}};

    for (const auto& [label, krausOperators] : cases) {
        SCOPED_TRACE(label);
        const double directInfidelity =
            CalculateChannelInfidelity(krausOperators);
        for (std::size_t repetition = 0; repetition < 5; ++repetition) {
            EXPECT_NEAR(
                CalculateChannelInfidelity(krausOperators),
                directInfidelity,
                1e-12)
                << "repetition=" << repetition;
        }
        const double independentInfidelity =
            krausOperators.front().rows() == 2
                ? IndependentOneQubitWrst(krausOperators)
                : IndependentTwoQubitWrst(krausOperators);
        const double tolerance =
            krausOperators.front().rows() == 2
                ? std::max(2e-8, directInfidelity * 2e-3)
                : std::max(2e-6, directInfidelity * 2e-2);

        EXPECT_NEAR(
            directInfidelity,
            independentInfidelity,
            tolerance);
    }
}

////////////////////////////////////////////////////////////
/// @brief Diluted-unitary channels use density-matrix Kraus evolution and reject state-vector evolution.
////////////////////////////////////////////////////////////
TEST_F(MixedUnitaryChannelTest, DilutedUnitaryBackendIntegration) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimDilutedUnitaryBackends");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-3, 1e-3, 1};
    const std::string noiseIdentifier =
        "NonunitaryWithDilutedUnitaryKraus(2|74012|PI/4)[CircuitLevel]";
    Noise noise(
        noiseIdentifier,
        noiseRange,
        "ChannelInfidelity(WRST)");
    ASSERT_TRUE(noise.ContainsNonunitaryEffects());
    ASSERT_EQ(noise.GetChannelCount(), 1u);
    EXPECT_NO_THROW(
        (void)noise.GetChannel(0)().GetQuestKrausMap(
            1e-3,
            1));

    const CircuitLayout layout = {
        {{"H", {{0}}}}};
    const std::unordered_map<std::string, CircuitLayout>
        circuitLayouts = {
            {"DilutedBackend", layout}};
    const std::unordered_map<
        PauliEigenstate,
        std::vector<std::pair<PauliOperator, std::string>>>
        initObs = {
            {PauliEigenstate{},
             {{PauliOperator{false, {{{0}, 'Z'}}},
               "DilutedBackend"}}}};

    for (const std::string& simulatorIdentifier :
         {std::string("DensityMatrix"),
          std::string("StateVector")}) {
        Noise backendNoise(
            noiseIdentifier,
            noiseRange,
            "ChannelInfidelity(WRST)");
        Encoding encoding(
            "None",
            simulatorIdentifier);
        encoding().Initialize(
            circuitLayouts,
            initObs,
            backendNoise,
            false,
            false,
            simulatorIdentifier);
        backendNoise.localization().Initialize(
            encoding,
            backendNoise);
        backendNoise.localization().UpdateNoiseParameter(
            1e-3,
            0);
        backendNoise.localization().ConstructNoiseMap(
            encoding,
            backendNoise);

        Simulator simulator(
            simulatorIdentifier,
            1,
            std::mt19937(74012U));
        if (simulatorIdentifier == "DensityMatrix") {
            EXPECT_NO_THROW(
                simulator().Evolve(
                    {layout},
                    {},
                    backendNoise));
        } else {
            EXPECT_THROW(
                simulator().Evolve(
                    {layout},
                    {},
                    backendNoise),
                std::runtime_error);
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Stochastic stabilizer identifiers normalize and construct through the factory, twirling, and mixture wrappers.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, NormalizationFactoryCloneAndWrappers) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimStochasticStabilizerFactory");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-6, 1e-2, 5};

    EXPECT_EQ(
        StochasticStabilizer::NormalizeArgumentFormat(" 1 | 0 "),
        "1|0");
    EXPECT_EQ(
        StochasticStabilizer::NormalizeArgumentFormat("2|4|2|2|2"),
        "2|4");
    EXPECT_EQ(
        StochasticStabilizer::NormalizeArgumentFormat("2|4|4|2|10"),
        "2|4|2|1|5");
    EXPECT_EQ(
        Channel::ConstructChannelIdentifier(
            "StochasticStabilizer(2|4|4|2|10)"),
        "StochasticStabilizer(2|4|2|1|5)");
    EXPECT_EQ(
        Channel::ConstructChannelIdentifier(
            "StochasticStabilizer(2|4|4|2|10)",
            true),
        "StochasticStabilizer_2_4_2_1_5_");

    for (const std::string& invalidArgs : {
             std::string(""),
             std::string("0|0"),
             std::string("30|0"),
             std::string("1|-1"),
             std::string("one|0"),
             std::string("1|0|0|0|0"),
             std::string("1|0|1|1"),
             std::string("1|0|1|1|1|1"),
             std::string("1,0")}) {
        EXPECT_THROW(
            StochasticStabilizer::NormalizeArgumentFormat(invalidArgs),
            std::invalid_argument)
            << invalidArgs;
    }

    Channel channel(
        "StochasticStabilizer(1|95000)",
        noiseRange);
    EXPECT_EQ(
        channel().GetChannelIdentifier(),
        "StochasticStabilizer(1|95000)");
    EXPECT_EQ(
        channel().Clone()->GetChannelIdentifier(),
        channel().GetChannelIdentifier());
    EXPECT_FALSE(channel().IsUnitary());
    EXPECT_TRUE(
        channel().HasParameterIndependentConditionalDistribution(1));
    EXPECT_TRUE(
        channel().HasParameterIndependentConditionalDistribution(2));

    Channel twirled(
        "PauliTwirling(StochasticStabilizer(1|95000))",
        noiseRange);
    Channel mixture(
        "Mixture(1|Depolarizing|1|StochasticStabilizer(1|95000))",
        noiseRange);
    EXPECT_NO_THROW(
        (void)twirled().GetKrausOperators(1e-3, 1));
    EXPECT_NO_THROW(
        (void)mixture().GetKrausOperators(1e-3, 1));
}

////////////////////////////////////////////////////////////
/// @brief Indexed ensembles persist positive simplex weights and share them across ratio variants.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, PersistedEnsemblesAndTargetedInvalidation) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimStochasticStabilizerPersistence");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-9, 1e-2, 5};

    for (const std::size_t count :
         {std::size_t{1}, std::size_t{2}, std::size_t{29}}) {
        const std::size_t index = 95010 + count;
        StochasticStabilizer channel(
            std::to_string(count) + "|" +
                std::to_string(index),
            noiseRange);
        const std::filesystem::path ratioFile =
            GetChannelDir() /
            channel.GetChannelIdentifier(true) /
            "StabilizerRatios.bin";
        const auto ratios =
            ReadNonidentityRatios(ratioFile);
        ASSERT_EQ(ratios.size(), count);
        double sum = 0.0;
        for (const auto& [label, weight] : ratios) {
            EXPECT_NE(label, "I");
            EXPECT_TRUE(
                GetStabilizerChannelPTMs(1).contains(label));
            EXPECT_GT(weight, 0.0);
            EXPECT_TRUE(std::isfinite(weight));
            sum += weight;
        }
        EXPECT_NEAR(sum, 1.0, 1e-12);
    }

    constexpr std::size_t count = 3;
    const std::string baseArgs = "3|95040";
    StochasticStabilizer baseChannel(
        baseArgs,
        noiseRange);
    const std::filesystem::path seedDirectory =
        GetChannelDir() /
        baseChannel.GetChannelIdentifier(true);
    const std::filesystem::path ratioFile =
        seedDirectory / "StabilizerRatios.bin";
    const auto originalRatios =
        ReadNonidentityRatios(ratioFile);
    const auto originalBytes =
        ReadBinaryFile(ratioFile);

    StochasticStabilizer weightedChannel(
        baseArgs + "|2|1|5",
        noiseRange);
    const std::filesystem::path weightedDirectory =
        GetChannelDir() /
        weightedChannel.GetChannelIdentifier(true);
    ASSERT_TRUE(std::filesystem::exists(weightedDirectory));
    EXPECT_EQ(
        ReadBinaryFile(ratioFile),
        originalBytes);
    EXPECT_EQ(
        ReadNonidentityRatios(ratioFile),
        originalRatios);
    StochasticStabilizer proportionalChannel(
        baseArgs + "|4|2|10",
        noiseRange);
    EXPECT_EQ(
        proportionalChannel.GetChannelIdentifier(),
        weightedChannel.GetChannelIdentifier());
    EXPECT_EQ(
        ReadBinaryFile(ratioFile),
        originalBytes);

    StochasticStabilizer differentIndexChannel(
        "3|95041",
        noiseRange);
    const std::filesystem::path differentIndexDirectory =
        GetChannelDir() /
        differentIndexChannel.GetChannelIdentifier(true);
    const std::filesystem::path differentRatioFile =
        GetChannelDir() /
        differentIndexChannel.GetChannelIdentifier(true) /
        "StabilizerRatios.bin";
    EXPECT_NE(
        ReadBinaryFile(differentRatioFile),
        originalBytes);

    const auto priorClearDataTargets =
        CLEAR_DATA_TARGETS;
    CLEAR_DATA_TARGETS = {
        "StochasticStabilizer(3|95040)"};
    StochasticStabilizer regeneratedVariant(
        baseArgs + "|2|1|5",
        noiseRange);
    CLEAR_DATA_TARGETS = priorClearDataTargets;
    EXPECT_FALSE(std::filesystem::exists(weightedDirectory));
    EXPECT_TRUE(std::filesystem::exists(differentIndexDirectory));
    EXPECT_NE(
        ReadBinaryFile(ratioFile),
        originalBytes);
    EXPECT_EQ(
        ReadNonidentityRatios(ratioFile).size(),
        count);
}

////////////////////////////////////////////////////////////
/// @brief Direct one- and two-qubit distributions are CPTP, nonnegative, and metric-correct.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, QuasiDistributionsKrausAndMetricResolution) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimStochasticStabilizerMathematics");
    const std::vector<double> targets = {
        1e-12, 1e-6, 1e-2};
    const std::tuple<double, double, std::size_t> noiseRange =
        {targets.front(), targets.back(), targets.size()};
    StochasticStabilizer channel(
        "3|95050|2|1|5",
        noiseRange);

    for (const std::size_t numQubits :
         {std::size_t{1}, std::size_t{2}}) {
        std::unordered_map<std::string, double>
            referenceConditionalDistribution;
        for (const double target : targets) {
            SCOPED_TRACE(
                "arity=" + std::to_string(numQubits) +
                ", target=" + ToScientificString(target));
            const auto quasiDistribution =
                channel.GetQuasiDistribution(
                    target,
                    numQubits);
            const auto& samplingDistribution =
                channel.GetSamplingDistribution(
                    target,
                    numQubits);
            EXPECT_EQ(
                samplingDistribution,
                quasiDistribution);

            double probabilitySum = 0.0;
            double negativity = 0.0;
            for (const auto& [label, probability] :
                 quasiDistribution) {
                EXPECT_TRUE(
                    GetStabilizerChannelPTMs(numQubits)
                        .contains(label));
                EXPECT_TRUE(std::isfinite(probability));
                EXPECT_GE(probability, 0.0);
                probabilitySum += probability;
                if (probability < 0.0) {
                    negativity += -probability;
                }
            }
            EXPECT_NEAR(probabilitySum, 1.0, 1e-12);
            EXPECT_DOUBLE_EQ(negativity, 0.0);

            double nonidentityProbability = 0.0;
            for (const auto& [label, probability] :
                 quasiDistribution) {
                if (label != "I") {
                    nonidentityProbability += probability;
                }
            }
            ASSERT_GT(nonidentityProbability, 0.0);
            std::unordered_map<std::string, double>
                conditionalDistribution;
            for (const auto& [label, probability] :
                 quasiDistribution) {
                if (label != "I") {
                    conditionalDistribution[label] =
                        probability /
                        nonidentityProbability;
                }
            }
            if (referenceConditionalDistribution.empty()) {
                referenceConditionalDistribution =
                    conditionalDistribution;
            } else {
                ASSERT_EQ(
                    conditionalDistribution.size(),
                    referenceConditionalDistribution.size());
                for (const auto& [label, probability] :
                     conditionalDistribution) {
                    ASSERT_TRUE(
                        referenceConditionalDistribution.contains(label));
                    EXPECT_NEAR(
                        probability,
                        referenceConditionalDistribution.at(label),
                        1e-11);
                }
            }

            const auto krausOperators =
                channel.GetKrausOperators(
                    target,
                    numQubits);
            ASSERT_FALSE(krausOperators.empty());
            const Eigen::Index krausDimension =
                krausOperators.front().rows();
            Eigen::MatrixXcd completeness =
                Eigen::MatrixXcd::Zero(
                    krausDimension,
                    krausDimension);
            for (const Eigen::MatrixXcd& krausOperator :
                 krausOperators) {
                ASSERT_EQ(
                    krausOperator.rows(),
                    krausDimension);
                ASSERT_EQ(
                    krausOperator.cols(),
                    krausDimension);
                ASSERT_TRUE(krausOperator.allFinite());
                completeness +=
                    krausOperator.adjoint() *
                    krausOperator;
            }
            EXPECT_TRUE(
                completeness.isApprox(
                    Eigen::MatrixXcd::Identity(
                        krausDimension,
                        krausDimension),
                    1e-10));
            Eigen::MatrixXd reconstructedPTM =
                Eigen::MatrixXd::Zero(
                    static_cast<Eigen::Index>(
                        std::pow(4, numQubits)),
                    static_cast<Eigen::Index>(
                        std::pow(4, numQubits)));
            for (const auto& [label, probability] :
                 quasiDistribution) {
                reconstructedPTM +=
                    probability *
                    GetStabilizerChannelPTMs(numQubits)
                        .at(label);
            }
            EXPECT_TRUE(
                reconstructedPTM.isApprox(
                    ComputePauliTransferMatrix(krausOperators),
                    1e-10));

            const double achievedWrst =
                CalculateChannelInfidelity(krausOperators);
            const double wrstTolerance =
                std::max(
                    4096.0 *
                        std::numeric_limits<double>::epsilon(),
                    target *
                        (numQubits == 1
                             ? 2e-3
                             : 2e-2));
            EXPECT_NEAR(
                achievedWrst,
                target,
                wrstTolerance);

            const double resolvedWrst =
                channel.ResolveChannelInfidelity(
                    target,
                    numQubits,
                    "ChannelInfidelity(AVG)");
            const double achievedAverage =
                CalculateAverageChannelInfidelity(
                    channel.GetKrausOperators(
                        resolvedWrst,
                        numQubits));
            EXPECT_NEAR(
                achievedAverage,
                target,
                std::max(5e-14, target * 1e-9));
        }
    }
}

////////////////////////////////////////////////////////////
/// @brief Optional two-qubit ratios omit zero-valued families and retain direct probabilities.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, TwoQubitFamilyRatiosAndZeroFamilies) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimStochasticStabilizerFamilies");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-5, 1e-2, 4};
    constexpr double target = 1e-3;
    constexpr std::size_t count = 3;
    const std::string baseArgs = "3|95060";
    StochasticStabilizer baseChannel(
        baseArgs,
        noiseRange);
    const std::filesystem::path seedDirectory =
        GetChannelDir() /
        baseChannel.GetChannelIdentifier(true);
    const auto ratios =
        ReadNonidentityRatios(
            seedDirectory /
            "StabilizerRatios.bin");
    ASSERT_EQ(ratios.size(), count);

    const auto BuildLocalLabel = [](
                                     const std::string& label,
                                     bool left) {
        if (!label.empty() && label.front() == 'R') {
            const char axis = label.back();
            const bool negative =
                label.size() > 1 && label[1] == '_';
            if (left) {
                return std::string(negative ? "R_" : "R") +
                    axis + "I";
            }
            return std::string(negative ? "R_I" : "RI") +
                axis;
        }
        return left ? label + "|I" : "I|" + label;
    };

    StochasticStabilizer rightOnly(
        baseArgs + "|0|1|0",
        noiseRange);
    const auto rightDistribution =
        rightOnly.GetQuasiDistribution(target, 2);
    ASSERT_EQ(rightDistribution.size(), count + 1);
    for (const auto& [label, ratio] : ratios) {
        (void)ratio;
        EXPECT_TRUE(
            rightDistribution.contains(
                BuildLocalLabel(label, false)));
        EXPECT_FALSE(
            rightDistribution.contains(
                BuildLocalLabel(label, true)));
    }
    EXPECT_FALSE(
        std::filesystem::exists(
            seedDirectory /
            "TwoQubitSeeds" /
            "TwoQubitCorrelatedLabels_0_1_0.bin"));

    StochasticStabilizer correlatedOnly(
        baseArgs + "|0|0|1",
        noiseRange);
    const auto correlatedDistribution =
        correlatedOnly.GetQuasiDistribution(target, 2);
    const std::filesystem::path correlatedFile =
        seedDirectory /
        "TwoQubitSeeds" /
        "TwoQubitCorrelatedLabels_0_0_1.bin";
    ASSERT_TRUE(std::filesystem::exists(correlatedFile));
    const auto correlatedLabels =
        ReadTwoQubitCorrelatedLabels(correlatedFile);
    ASSERT_EQ(correlatedLabels.size(), count);
    std::unordered_set<std::string>
        uniqueCorrelatedLabels;
    for (const auto& [singleQubitLabel, twoQubitLabel] :
         correlatedLabels) {
        EXPECT_TRUE(ratios.contains(singleQubitLabel));
        uniqueCorrelatedLabels.insert(twoQubitLabel);
        EXPECT_TRUE(
            correlatedDistribution.contains(twoQubitLabel));
    }
    EXPECT_EQ(
        correlatedDistribution.size(),
        uniqueCorrelatedLabels.size() + 1);
}

////////////////////////////////////////////////////////////
/// @brief Stochastic stabilizer noise runs on stabilizer and density backends and rejects state vectors.
////////////////////////////////////////////////////////////
TEST(StochasticStabilizerTest, BackendIntegration) {
    ScopedResourcesPath scopedResources(
        std::filesystem::temp_directory_path() /
        "FaultSimStochasticStabilizerBackends");
    const std::tuple<double, double, std::size_t> noiseRange =
        {1e-3, 1e-3, 1};
    const std::string noiseIdentifier =
        "StochasticStabilizer(2|95070)[CircuitLevel]";
    Noise noise(
        noiseIdentifier,
        noiseRange,
        "ChannelInfidelity(WRST)");
    EXPECT_TRUE(noise.ContainsNonunitaryEffects());
    EXPECT_NO_THROW(
        (void)noise.GetChannel(0)().GetQuestKrausMap(
            1e-3,
            1));

    const CircuitLayout layout = {
        {{"H", {{0}}}}};
    const std::unordered_map<std::string, CircuitLayout>
        circuitLayouts = {
            {"StochasticStabilizerBackend", layout}};
    const std::unordered_map<
        PauliEigenstate,
        std::vector<std::pair<PauliOperator, std::string>>>
        initObs = {
            {PauliEigenstate{},
             {{PauliOperator{false, {{{0}, 'Z'}}},
               "StochasticStabilizerBackend"}}}};

    for (const std::string& simulatorIdentifier :
         {std::string("StabilizerState"),
          std::string("DensityMatrix"),
          std::string("StateVector")}) {
        Noise backendNoise(
            noiseIdentifier,
            noiseRange,
            "ChannelInfidelity(WRST)");
        Encoding encoding(
            "None",
            simulatorIdentifier);
        encoding().Initialize(
            circuitLayouts,
            initObs,
            backendNoise,
            false,
            false,
            simulatorIdentifier);
        backendNoise.localization().Initialize(
            encoding,
            backendNoise);
        backendNoise.localization().UpdateNoiseParameter(
            1e-3,
            0);
        backendNoise.localization().ConstructNoiseMap(
            encoding,
            backendNoise);

        Simulator simulator(
            simulatorIdentifier,
            1,
            std::mt19937(95070U));
        if (simulatorIdentifier == "StateVector") {
            EXPECT_THROW(
                simulator().Evolve(
                    {layout},
                    {},
                    backendNoise),
                std::runtime_error);
        } else {
            EXPECT_NO_THROW(
                simulator().Evolve(
                    {layout},
                    {},
                    backendNoise));
        }
    }
}

///////////////////////////////////////////
/// @brief Test for zero-target infidelity optimization stability.
///
/// This test checks that optimization-based channels can evaluate
/// strength at zero target infidelity without division-by-zero behavior.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ZeroTargetInfidelityOptimizationStability) {
    const std::size_t numQubits = 1;
    const double zeroTargetInfidelity = 0.0;

    const double nonunitaryStrength = nonunitary2->GetStrength(zeroTargetInfidelity, numQubits);
    EXPECT_TRUE(std::isfinite(nonunitaryStrength))
        << "Nonunitary zero-target strength should be finite";

    const double fixedRatiosStrength = fixedRatios3->GetStrength(zeroTargetInfidelity, numQubits);
    EXPECT_TRUE(std::isfinite(fixedRatiosStrength))
        << "NonunitaryWithFixedRatios zero-target strength should be finite";
}

///////////////////////////////////////////
/// @brief Test boundary validation for nonunitary argument normalization.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NonunitaryNormalizationRejectsSingleOperator) {
    EXPECT_THROW(
        Nonunitary::NormalizeArgumentFormat("1|0"),
        std::invalid_argument);
    EXPECT_THROW(
        NonunitaryWithFixedRatios::NormalizeArgumentFormat("1|0"),
        std::invalid_argument);
}

///////////////////////////////////////////
/// @brief Test for numerical stability
///
/// This test checks that the functions are numerically stable
/// for various input ranges and edge cases.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, NumericalStability) {
    // Test with a very small target infidelity
    double smallInfidelity = 1e-10;
    auto smallKraus = balancedDepolarizing->GetKrausOperators(smallInfidelity, 1);
    EXPECT_FALSE(smallKraus.empty()) << "Should handle very small target infidelities";
    
    // Test that all Kraus operators are finite
    for (const auto& op : smallKraus) {
        EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for small target infidelity";
    }
    
    // Test with a large reachable target infidelity
    double largeReachableInfidelity = 0.6;
    auto largeKraus = balancedDepolarizing->GetKrausOperators(largeReachableInfidelity, 1);
    EXPECT_FALSE(largeKraus.empty()) << "Should handle large reachable target infidelities";
    
    // Test that all Kraus operators are finite
    for (const auto& op : largeKraus) {
        EXPECT_TRUE(op.allFinite()) << "Kraus operators should be finite for large reachable target infidelity";
    }
    
    // Test that channel preserves trace for extreme values
    Eigen::MatrixXcd testState = (Eigen::MatrixXcd(2, 2) << 0.5, 0.5, 0.5, 0.5).finished();
    auto smallResult = ApplyChannel(smallKraus, testState);
    auto largeResult = ApplyChannel(largeKraus, testState);
    
    EXPECT_NEAR(smallResult.trace().real(), 1.0, 1e-10) << "Channel should preserve trace for small strength";
    EXPECT_NEAR(largeResult.trace().real(), 1.0, 1e-10) << "Channel should preserve trace for large strength";
}

////////////////////////////////////////////////////////////
/// @brief Verify balanced depolarizing rejects unreachable target infidelity.
////////////////////////////////////////////////////////////
TEST_F(ChannelImplementationsTest, BalancedDepolarizingRejectsUnreachableTargetInfidelity) {
    EXPECT_THROW(
        balancedDepolarizing->GetKrausOperators(0.99, 1),
        std::runtime_error);
}

///////////////////////////////////////////
/// @brief Single-qubit Kraus completeness, TP PTM first row, and PTM vs Kraus for every concrete channel fixture.
///
/// Uses a moderate target infidelity; tolerances are tighter for analytic Kraus channels than for Kraus-from-Choi paths.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, ChannelConstructionValiditySingleQubitAllTypes) {
    // Values chosen to reduce collisions with stale on-disk Kraus/PTM caches from older builds.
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
            /*krausTol*/ 5e-9,
            /*ptmTol*/ 2e-9,
            /*matchTol*/ 1e-10);
    }
}

///////////////////////////////////////////
/// @brief Repeat the single-qubit structural checks using each channel's two-qubit construction.
///////////////////////////////////////////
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
            /*krausTol*/ 2e-8,
            /*ptmTol*/ 2e-8,
            /*matchTol*/ 5e-9);
    }
}

///////////////////////////////////////////
/// @brief Diagnostic: for fixed single-qubit Kraus/PTM, Kronecker-extended PTM must match PTM rebuilt from tensor-extended Kraus.
///
/// If this fails, `ExtendChannel` for PTMs disagrees with tensor products of Kraus operators under `ComputePauliTransferMatrix`.
///////////////////////////////////////////
TEST_F(ChannelImplementationsTest, TensorExtensionPtmVsKrausPtmDiagnosticTwoQubits) {
    const double dampingStrength = 0.07;
    Eigen::MatrixXcd K0(2, 2), K1(2, 2);
    K0 << 1.0, 0.0,
        0.0, std::sqrt(1.0 - dampingStrength);
    K1 << 0.0, std::sqrt(dampingStrength),
        0.0, 0.0;
    const std::vector<Eigen::MatrixXcd> ampOneQ = {K0, K1};
    const Eigen::MatrixXd ptmAmp1 = ComputePauliTransferMatrix(ampOneQ);
    const Eigen::MatrixXd ptmAmpKron = ExtendChannel(ptmAmp1, 2);
    const std::vector<Eigen::MatrixXcd> ampTwoQ = ExtendChannel(ampOneQ, 2);
    const Eigen::MatrixXd ptmAmpFromKraus = ComputePauliTransferMatrix(ampTwoQ);
    EXPECT_TRUE(ptmAmpKron.isApprox(ptmAmpFromKraus, 1e-10))
        << "Amplitude damping: ExtendChannel(PTM)^⊗2 should match ComputePauliTransferMatrix(ExtendChannel(Kraus))";

    const double p = 0.08;
    const std::vector<Eigen::MatrixXcd> depOneQ = {
        std::sqrt(1 - p) * I,
        std::sqrt(p / 3.0) * X,
        std::sqrt(p / 3.0) * Y,
        std::sqrt(p / 3.0) * Z};
    const Eigen::MatrixXd ptmDep1 = ComputePauliTransferMatrix(depOneQ);
    const Eigen::MatrixXd ptmDepKron = ExtendChannel(ptmDep1, 2);
    const std::vector<Eigen::MatrixXcd> depTwoQ = ExtendChannel(depOneQ, 2);
    const Eigen::MatrixXd ptmDepFromKraus = ComputePauliTransferMatrix(depTwoQ);
    EXPECT_TRUE(ptmDepKron.isApprox(ptmDepFromKraus, 1e-10))
        << "Balanced depolarizing tensor check: Kronecker PTM vs Kraus-derived PTM";

    const Eigen::MatrixXcd phaseGate =
        (-std::complex<double>(0, 1) * Z / 4.0).exp();
    const std::vector<Eigen::MatrixXcd> uniOneQ = {phaseGate};
    const Eigen::MatrixXd ptmUni1 = ComputePauliTransferMatrix(uniOneQ);
    const Eigen::MatrixXd ptmUniKron = ExtendChannel(ptmUni1, 2);
    const std::vector<Eigen::MatrixXcd> uniTwoQ = ExtendChannel(uniOneQ, 2);
    const Eigen::MatrixXd ptmUniFromKraus = ComputePauliTransferMatrix(uniTwoQ);
    EXPECT_TRUE(ptmUniKron.isApprox(ptmUniFromKraus, 1e-10))
        << "Unitary tensor check: Kronecker PTM vs Kraus-derived PTM";
}
