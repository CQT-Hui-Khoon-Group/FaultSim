////////////////////////////////////////////////////////////
/// @file test_decoding.cpp
/// @brief Tests for decoding configuration, construction, and integration with encoding and noise
///
/// Covers decoder normalization, topology-cache reuse, and synthetic minimum-weight perfect matching (MWPM) outcomes
/// with localized probability and logical-parity checks.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Circuit.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Decoding/MWPM.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/None.hpp>
#include <Simulation/Encoding/RotatedSurfaceCode.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Operations.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Utility/Serialization.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <set>
#include <stdexcept>
#include <string>
#include <test_paths.hpp>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Outcome probability of a synthetic boundary event; equals the probability ErrorCorrectionCodeBase gives its
///        artificial boundary outcomes.
////////////////////////////////////////////////////////////
static constexpr double SYNTHETIC_BOUNDARY_PROBABILITY = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance on a matching edge weight, the log-odds of its probability.
////////////////////////////////////////////////////////////
static constexpr double MWPM_EDGE_WEIGHT_TOLERANCE = 1e-4;

////////////////////////////////////////////////////////////
/// @brief Builds a detector at one three-dimensional (3D) lattice coordinate and one measurement cycle.
///
/// @param x X coordinate.
/// @param y Y coordinate.
/// @param z Z coordinate.
/// @param cycle Measurement cycle index.
/// @return Detector keyed by the lattice coordinate.
////////////////////////////////////////////////////////////
static Detector MakeLatticeDetector(std::uint16_t x, std::uint16_t y, std::uint16_t z, std::uint64_t cycle = 0) {
  return Detector{{QubitCoordinates{x, y, z}, {cycle}}};
}

////////////////////////////////////////////////////////////
/// @brief Creates disjoint two-detector events with known logical flips.
///
/// @param pairCount Number of disjoint detector pairs to create.
/// @return Fault events whose selected defects have a predictable observable answer.
////////////////////////////////////////////////////////////
static std::vector<FaultEvent> BuildKnownAnswerFaultEvents(std::uint64_t pairCount) {
  std::vector<FaultEvent> faultEvents;
  faultEvents.reserve(pairCount);
  for (std::uint64_t pairIndex = 0; pairIndex < pairCount; ++pairIndex) {
    const Detector firstDetector = MakeLatticeDetector(static_cast<std::uint16_t>(2 * pairIndex), 0, 0);
    const Detector secondDetector = MakeLatticeDetector(static_cast<std::uint16_t>((2 * pairIndex) + 1), 0, 0);
    FaultEvent faultEvent;
    faultEvent.faultOperationType = "X";
    faultEvent.circuitLocation = {0, "KnownPair", {firstDetector.begin()->first}};
    faultEvent.outcomes.push_back(
        {0.1, {firstDetector, secondDetector}, {{QubitCoordinates{static_cast<std::uint16_t>(pairIndex)}, {'Z'}}}});
    faultEvents.push_back(faultEvent);
  }
  return faultEvents;
}

////////////////////////////////////////////////////////////
/// @brief Builds an X fault event with one detector, logical labels, and a specified branch.
///
/// @param detector Detector incidence and family.
/// @param locationQubit Coordinate identifying the event's physical location.
/// @param outcomeProbability Probability assigned to the synthetic outcome.
/// @param observables Logical coordinates mapped to Pauli flip labels.
/// @param branchId Conditional outcome-branch identifier.
/// @return Single-outcome fault event.
////////////////////////////////////////////////////////////
static FaultEvent BuildSingleDetectorMwpmFaultEvent(
    const Detector& detector,
    const QubitCoordinates& locationQubit,
    const double outcomeProbability,
    const QubitPauliCorrections& observables,
    const std::uint64_t branchId = 0) {
  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, "I", {locationQubit}};
  faultEvent.outcomes.push_back({outcomeProbability, {detector}, observables, branchId});
  return faultEvent;
}

////////////////////////////////////////////////////////////
/// @brief Initializes an identity-body fixture and the localized decoder-probability schedule.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param qubits Qubit coordinates.
////////////////////////////////////////////////////////////
static void InitializeDecoderNoiseSchedule(
    Encoding& encoding,
    Noise& noise,
    const std::vector<QubitCoordinates>& qubits) {
  const std::string circuitIdentifier = "MWPMProbabilitySchedule";
  CircuitLayout circuitLayout(1);
  circuitLayout.front()["I"] = qubits;

  const QubitCoordinates& observableQubit = qubits.front();
  const PauliEigenstate initialization{{observableQubit, {'Z', true}}};
  const PauliOperator observable{false, {{observableQubit, 'Z'}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitIdentifier, circuitLayout}};
  const CircuitConfigurationMap initializationObservableConfigs = {{initialization, {{observable, circuitIdentifier}}}};

  encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @class DecodingTest
/// @brief Test fixture for decoding tests
///
/// Provides a temporary directory that a test can use as an isolated resource root.
////////////////////////////////////////////////////////////
class DecodingTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initializes the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      testDir = GetTestScratchPath() / "FaultSimDecodingTest";
      std::filesystem::create_directories(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Removes the fixture's temporary directory.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(testDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding per-test fixture files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path testDir;
};

////////////////////////////////////////////////////////////
/// @class ScopedDecodingResourcesRoot
/// @brief Isolated decoder resource scope that restores global cache/logging settings.
////////////////////////////////////////////////////////////
class ScopedDecodingResourcesRoot {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Saves the resource/cache settings and selects this scope's test directory, clearing its existing
    ///        contents.
    ///
    /// @param resourcesPath Isolated resource directory used by the fixture.
    ////////////////////////////////////////////////////////////
    explicit ScopedDecodingResourcesRoot(const std::filesystem::path& resourcesPath)
        : priorResourcesPath(RESOURCES_PATH),
          priorResetCache(RESET_CACHE),
          priorClearDataTargets(CLEAR_DATA_TARGETS),
          priorLogging(LOGGING),
          resourcesPath(resourcesPath) {
      RESOURCES_PATH = resourcesPath;
      std::filesystem::remove_all(RESOURCES_PATH);
      std::filesystem::create_directories(RESOURCES_PATH);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Restores the saved resource/cache settings and removes this scope's fixture directory.
    ////////////////////////////////////////////////////////////
    ~ScopedDecodingResourcesRoot() {
      RESET_CACHE = priorResetCache;
      CLEAR_DATA_TARGETS = priorClearDataTargets;
      LOGGING = priorLogging;
      RESOURCES_PATH = priorResourcesPath;
      std::filesystem::remove_all(resourcesPath);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Disables copying of the scope guard to preserve single ownership of cleanup.
    ////////////////////////////////////////////////////////////
    ScopedDecodingResourcesRoot(const ScopedDecodingResourcesRoot&) = delete;

    ////////////////////////////////////////////////////////////
    /// @brief Disables assignment of the scope guard to preserve single ownership of cleanup.
    ////////////////////////////////////////////////////////////
    ScopedDecodingResourcesRoot& operator=(const ScopedDecodingResourcesRoot&) = delete;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Resource root saved for restoration.
    ////////////////////////////////////////////////////////////
    std::filesystem::path priorResourcesPath;

    ////////////////////////////////////////////////////////////
    /// @brief Cache-reset flag saved for restoration.
    ////////////////////////////////////////////////////////////
    bool priorResetCache = false;

    ////////////////////////////////////////////////////////////
    /// @brief Selective cache targets saved for restoration.
    ////////////////////////////////////////////////////////////
    decltype(CLEAR_DATA_TARGETS) priorClearDataTargets;

    ////////////////////////////////////////////////////////////
    /// @brief Logging level saved for restoration.
    ////////////////////////////////////////////////////////////
    Logging priorLogging = Logging::INFO;

    ////////////////////////////////////////////////////////////
    /// @brief Resource directory owned by this test scope.
    ////////////////////////////////////////////////////////////
    std::filesystem::path resourcesPath;
};

////////////////////////////////////////////////////////////
/// @brief Mode-specific clearing rebuilds only the selected topology; broad targets rebuild all modes.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMModeSpecificCacheInvalidation) {
  ScopedDecodingResourcesRoot resources(GetTestResourcesPath() / "MWPMModeSpecificCacheInvalidation");
  RESET_CACHE = false;
  const std::vector<DecoderFaultModelMode> modes{
      DecoderFaultModelMode::ADAPTIVE, DecoderFaultModelMode::UNIFORM_GENERAL, DecoderFaultModelMode::UNIFORM_PAULI};
  for (const std::string target : {"MWPM(UniformGeneral)", "MWPM(UniformPauli)", "MWPM", "Decoding"}) {
    SCOPED_TRACE(target);
    CLEAR_DATA_TARGETS.clear();
    Noise noise("Depolarizing[CodeCapacity]", {.001, .001, 1}, "ChannelInfidelity(AVG)");
    Encoding encoding("RepetitionCode(Z|3)");
    const PauliEigenstate initialization{{{0, 0}, {'Z', true}}};
    const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
    const std::string circuitId = "SelectiveClear" + target;
    encoding().Initialize(
        {{circuitId, {{{"I", {{0, 0}}}}}}},
        {{initialization, {{observable, circuitId}}}},
        noise,
        false,
        false,
        "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(.001, 0);
    std::vector<std::filesystem::file_time_type> timestamps;
    for (const auto mode : modes) {
      MWPM first(encoding, noise, circuitId, mode);
      const auto path =
          BuildMWPMTopologyCacheRoot(encoding(), noise, circuitId, initialization, observable, mode) / "Topology.bin";
      ASSERT_TRUE(std::filesystem::exists(path));
      std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now() - std::chrono::hours(24));
      timestamps.push_back(std::filesystem::last_write_time(path));
    }
    CLEAR_DATA_TARGETS = {ConstructDataCacheClearTargetIdentifier(target)};
    for (std::size_t i = 0; i < modes.size(); ++i) {
      const auto mode = modes[i];
      SCOPED_TRACE(DecoderFaultModelIdentifier(mode));
      MWPM reopened(encoding, noise, circuitId, mode);
      const auto path =
          BuildMWPMTopologyCacheRoot(encoding(), noise, circuitId, initialization, observable, mode) / "Topology.bin";
      ASSERT_TRUE(std::filesystem::exists(path));
      const bool expectedClear =
          (target == "MWPM" || target == "Decoding" || target == DecoderFaultModelIdentifier(mode));
      EXPECT_EQ(std::filesystem::last_write_time(path) != timestamps[i], expectedClear);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Depolarizing noise keeps each configured strength range and the canonical Depolarizing identifier.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, DepolarizingNoiseConstructsAcrossConfiguredRanges) {
  const std::vector<std::tuple<double, double, std::size_t>> testRanges = {
      {0.001, 0.01, 5}, {0.01, 0.1, 10}, {0.1, 1.0, 20}};

  for (const auto& range : testRanges) {
    SCOPED_TRACE(std::get<2>(range));
    const Noise noise("Depolarizing", range);
    EXPECT_EQ(noise.GetChannelInfidelityRange(), range);
    EXPECT_EQ(noise.GetNoiseIdentifier(), Noise::ConstructNoiseIdentifier("Depolarizing"));
  }
}

////////////////////////////////////////////////////////////
/// @brief Decoder identifier normalization maps None/Native aliases to the native identifier.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, DecoderIdentifierNormalizationMapsNoneAndNative) {
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("None"), NATIVE_DECODER_IDENTIFIER);
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("none"), NATIVE_DECODER_IDENTIFIER);
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("Native"), NATIVE_DECODER_IDENTIFIER);
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("NATIVE"), NATIVE_DECODER_IDENTIFIER);
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("MWPM"), "MWPM");
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("MWPM(UniformPauli)", true), "MWPM_UniformPauli_");
}

////////////////////////////////////////////////////////////
/// @brief A name that is neither a native/none alias nor a registered decoder family throws, naming the function
///        and the name, from ConstructDecoderIdentifier, the Decoding constructor and decoder filtering; family
///        names are case-sensitive.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, UnknownDecoderNamesThrow) {
  for (const std::string name : {"MWMP", "mwpm", "MWPM/Debug", "NATIVE(Unknown)", ""}) {
    SCOPED_TRACE("'" + name + "'");
    try {
      (void)Decoding::ConstructDecoderIdentifier(name);
      ADD_FAILURE() << "accepted '" << name << "'";
    } catch (const std::invalid_argument& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("Decoding::ConstructDecoderIdentifier"), std::string::npos) << message;
      EXPECT_NE(message.find("'" + name + "'"), std::string::npos) << message;
    }
    EXPECT_THROW(Decoding({"Native", name}), std::invalid_argument);
  }
  Encoding surface("RotatedSurfaceCode(3)");
  EXPECT_THROW(Encoding::FilterSupportedDecoders(surface(), {"MWPM", "MWMP"}), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief A registered decoder that an encoding does not support is dropped, with a warning only in verbose mode,
///        while the supported decoders are kept.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, UnsupportedRegisteredDecoderWarnsOnlyWhenVerbose) {
  const Logging priorLogging = LOGGING;
  Encoding none("None");
  const std::vector<std::string> requested = {"Native", "MWPM"};

  LOGGING = Logging::INFO;
  testing::internal::CaptureStderr();
  EXPECT_EQ(Encoding::FilterSupportedDecoders(none(), requested, true), std::vector<std::string>{"Native"});
  EXPECT_EQ(testing::internal::GetCapturedStderr(), "");

  LOGGING = Logging::VERBOSE;
  testing::internal::CaptureStderr();
  EXPECT_EQ(Encoding::FilterSupportedDecoders(none(), requested, true), std::vector<std::string>{"Native"});
  const std::string warning = testing::internal::GetCapturedStderr();
  LOGGING = priorLogging;
  EXPECT_EQ(warning, "Warning: None does not support: MWPM\nContinuing with: Native\n\n");
}

////////////////////////////////////////////////////////////
/// @brief Decoder identifiers list exactly the configured decoders; Native is never added by default.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, GetDecoderIdentifiersListsOnlyConfiguredDecoders) {
  EXPECT_EQ(Decoding({"MWPM"}).GetDecoderIdentifiers(), (std::vector<std::string>{"MWPM"}));
  EXPECT_EQ(Decoding({"None"}).GetDecoderIdentifiers(), (std::vector<std::string>{NATIVE_DECODER_IDENTIFIER}));
  EXPECT_EQ(
      Decoding({"NATIVE", "MWPM"}).GetDecoderIdentifiers(),
      (std::vector<std::string>{NATIVE_DECODER_IDENTIFIER, "MWPM"}));
}

////////////////////////////////////////////////////////////
/// @brief Native decoding initializes without constructing algorithmic decoders.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, NativeDecoderIdentifierDoesNotRequireAlgorithmicInitialization) {
  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"None"});

  EXPECT_NO_THROW(decoding.Initialize({}, noise));
  EXPECT_TRUE(decoding.Decode({}).empty());
}

////////////////////////////////////////////////////////////
/// @brief Native-only encodings skip native initialization and reject algorithmic decoders.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, NativeOnlyEncodingChecksDecoderSupport) {
  Encoding encoding("None");
  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding nativeDecoding({"Native"});
  Decoding algorithmicDecoding({"MWPM"});

  EXPECT_FALSE(encoding().CheckDecoderSupport(nativeDecoding.GetDecoderIdentifiers()));
  EXPECT_TRUE(encoding().GetFaultOutcomes(noise, "").empty());
  EXPECT_THROW(encoding().CheckDecoderSupport(algorithmicDecoding.GetDecoderIdentifiers()), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Approximation tolerance isolates fault-outcome and MWPM topology caches.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, ApproximationToleranceSeparatesDecoderCaches) {
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise exactNoise(
      "Depolarizing[CircuitLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)", NoisePlacement::AFTER, 0.0);
  Noise approximateNoise(
      "Depolarizing[CircuitLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)", NoisePlacement::AFTER, 0.05);
  const PauliEigenstate initialization{{QubitCoordinates{0, 0}, {'Z', true}}};
  const PauliOperator observable{false, {{QubitCoordinates{0, 0}, 'Z'}}};
  const std::string circuitIdentifier = "ToleranceCacheIdentity";

  const auto exactFaultOutcomePath =
      BuildFaultOutcomeCachePath(encoding(), exactNoise, circuitIdentifier, initialization, observable);
  const auto approximateFaultOutcomePath =
      BuildFaultOutcomeCachePath(encoding(), approximateNoise, circuitIdentifier, initialization, observable);
  const auto exactTopologyRoot =
      BuildMWPMTopologyCacheRoot(encoding(), exactNoise, circuitIdentifier, initialization, observable);
  const auto approximateTopologyRoot =
      BuildMWPMTopologyCacheRoot(encoding(), approximateNoise, circuitIdentifier, initialization, observable);

  EXPECT_NE(exactFaultOutcomePath, approximateFaultOutcomePath);
  EXPECT_NE(exactTopologyRoot, approximateTopologyRoot);
  EXPECT_EQ(exactFaultOutcomePath.string().find("DecompositionApproximationTolerance"), std::string::npos);
  EXPECT_NE(approximateFaultOutcomePath.string().find("DecompositionApproximationTolerance"), std::string::npos);
}

////////////////////////////////////////////////////////////
/// @brief MWPM reuses valid topology and in-memory outcomes but rebuilds corrupt or stale logical labels.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMWarmTopologyValidatesSourceOutcomesAndRebuildsStaleLabels) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimDecodingWarmCacheTest");
  LOGGING = Logging::NONE;

  const std::string circuitId = "MWPMContextWarmCache";
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  circuitLayouts[circuitId] = {{{"I", {QubitCoordinates{0, 0}}}}};

  const PauliEigenstate initialization{{QubitCoordinates{0, 0}, {'Z', true}}};
  const PauliOperator observable{false, {{QubitCoordinates{0, 0}, 'Z'}}};
  CircuitConfigurationMap initializationObservableConfigs;
  initializationObservableConfigs[initialization].push_back({observable, circuitId});

  std::vector<std::filesystem::path> topologyPaths;
  std::vector<std::filesystem::path> faultOutcomePaths;
  for (const NoisePlacement placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
    RESET_CACHE = true;
    Encoding encoding("RotatedSurfaceCode(3)");
    Noise noise("Depolarizing[CircuitLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)", placement);
    encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);

    Decoding coldDecoding({"MWPM"});
    ASSERT_NO_THROW(coldDecoding.Initialize(encoding, noise, circuitId));

    const std::filesystem::path topologyPath =
        BuildMWPMTopologyCacheRoot(encoding(), noise, circuitId, initialization, observable) / "Topology.bin";
    const std::filesystem::path faultOutcomesPath =
        BuildFaultOutcomeCachePath(encoding(), noise, circuitId, initialization, observable);
    ASSERT_TRUE(std::filesystem::exists(topologyPath));
    ASSERT_TRUE(std::filesystem::exists(faultOutcomesPath));
    EXPECT_NE(topologyPath.string().find("NoisePlacement/" + NoisePlacementToString(placement)), std::string::npos);
    EXPECT_NE(
        faultOutcomesPath.string().find("NoisePlacement/" + NoisePlacementToString(placement)), std::string::npos);
    topologyPaths.push_back(topologyPath);
    faultOutcomePaths.push_back(faultOutcomesPath);

    RESET_CACHE = false;
    const auto identityPath = std::filesystem::path(faultOutcomesPath.string() + ".model");
    ASSERT_TRUE(std::filesystem::exists(identityPath));
    {
      std::ofstream stale(identityPath);
      stale << R"({"model":"different preparation"})";
    }
    Encoding reconstructed("RotatedSurfaceCode(3)");
    reconstructed().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
    noise.localization().Initialize(reconstructed, noise);
    noise.localization().ConstructNoiseMap(reconstructed, noise);
    ASSERT_FALSE(reconstructed().GetFaultOutcomes(noise, circuitId).empty());
    {
      std::ifstream current(identityPath);
      const auto identity = nlohmann::json::parse(current);
      EXPECT_EQ(
          identity.at("model"),
          dynamic_cast<ErrorCorrectionCodeBase&>(reconstructed()).GetFaultCalibrationIdentity(noise, {initialization}));
    }
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    std::filesystem::remove(faultOutcomesPath);
    ASSERT_FALSE(std::filesystem::exists(faultOutcomesPath));

    Decoding warmDecoding({"MWPM"});
    ASSERT_NO_THROW(warmDecoding.Initialize(encoding, noise, circuitId));
    EXPECT_TRUE(std::filesystem::exists(topologyPath));
    EXPECT_FALSE(std::filesystem::exists(faultOutcomesPath))
        << "warm MWPM initialization should use its placement-specific topology cache";

    const auto validTopologySize = std::filesystem::file_size(topologyPath);
    {
      std::ofstream trailingData(topologyPath, std::ios::binary | std::ios::app);
      ASSERT_TRUE(trailingData.is_open());
      trailingData.put('\0');
    }
    ASSERT_EQ(std::filesystem::file_size(topologyPath), validTopologySize + 1U);

    Decoding rebuiltDecoding({"MWPM"});
    ASSERT_NO_THROW(rebuiltDecoding.Initialize(encoding, noise, circuitId));
    EXPECT_EQ(std::filesystem::file_size(topologyPath), validTopologySize)
        << "structurally incompatible topology data should rebuild from fault outcomes";

    std::streampos observablePosition;
    char correctObservable = '\0';
    {
      std::ifstream topology(topologyPath, std::ios::binary);
      ReadBinaryString(topology, topologyPath);
      const auto detectorCount = ReadBinaryPod<std::uint64_t>(topology, topologyPath);
      for (std::uint64_t i = 0; i < detectorCount; ++i) {
        ReadBinaryDetector(topology, topologyPath);
      }
      ASSERT_GT(ReadBinaryPod<std::uint64_t>(topology, topologyPath), 0U);
      ReadBinaryQubitCoordinates(topology, topologyPath);
      observablePosition = topology.tellg();
      correctObservable = ReadBinaryPod<char>(topology, topologyPath);
    }
    {
      std::fstream topology(topologyPath, std::ios::binary | std::ios::in | std::ios::out);
      topology.seekp(observablePosition);
      topology.put((correctObservable == 'X') ? 'Z' : 'X');
    }
    ASSERT_EQ(std::filesystem::file_size(topologyPath), validTopologySize);
    Decoding relabeledDecoding({"MWPM"});
    ASSERT_NO_THROW(relabeledDecoding.Initialize(encoding, noise, circuitId));
    {
      std::ifstream topology(topologyPath, std::ios::binary);
      topology.seekg(observablePosition);
      EXPECT_EQ(ReadBinaryPod<char>(topology, topologyPath), correctObservable)
          << "readable topology with stale logical labels must rebuild from current outcomes";
    }
  }

  ASSERT_EQ(topologyPaths.size(), 2u);
  EXPECT_NE(topologyPaths[0], topologyPaths[1]);
  EXPECT_NE(faultOutcomePaths[0], faultOutcomePaths[1]);
  EXPECT_TRUE(std::filesystem::exists(topologyPaths[0]));
  EXPECT_TRUE(std::filesystem::exists(topologyPaths[1]));
}

////////////////////////////////////////////////////////////
/// @struct DecodingCountedSurface
/// @brief Distance-three surface code that counts fault-outcome retrievals.
////////////////////////////////////////////////////////////
struct DecodingCountedSurface : RotatedSurfaceCode {
    ////////////////////////////////////////////////////////////
    /// @brief Constructs the distance-three cache-reuse fixture.
    ////////////////////////////////////////////////////////////
    DecodingCountedSurface() : RotatedSurfaceCode("3") {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Calls to the ordinary outcome provider.
    ////////////////////////////////////////////////////////////
    mutable std::size_t requests = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Counts retrievals while preserving the selected calibration policy.
    ///
    /// @param noise Initialized localized noise model.
    /// @param id Circuit/readout identifier.
    /// @param mode Calibration policy forwarded to the surface code.
    /// @return Ordinary calibrated fault outcomes.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& id,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const override {
      ++requests;
      return RotatedSurfaceCode::GetFaultOutcomes(noise, id, mode);
    }
};

////////////////////////////////////////////////////////////
/// @brief A validated warm topology skips outcome retrieval, also for a fresh code object; an invalid validation file
/// triggers one rebuild, after which the topology is warm again.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMValidatedTopologySkipsOutcomeRetrieval) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimValidatedTopologyTest");

  LOGGING = Logging::NONE;
  RESET_CACHE = false;
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[CircuitLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)");
  const std::string id = "ValidatedTopology";
  const PauliEigenstate init{{{0, 0}, {'Z', true}}};
  const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
  encoding().Initialize(
      {{id, {{{"I", {{0, 0}}}}}}}, {{init, {{observable, id}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
  DecodingCountedSurface code;
  static_cast<RotatedSurfaceCode&>(code) = dynamic_cast<const RotatedSurfaceCode&>(encoding());
  const auto root = BuildMWPMTopologyCacheRoot(code, noise, id, init, observable);
  std::filesystem::remove(root / "Topology.validation");
  MWPM cold(code, noise, id);
  EXPECT_EQ(code.requests, 1U);
  code.requests = 0;
  MWPM warm(code, noise, id);
  EXPECT_EQ(code.requests, 0U);
  EXPECT_EQ(cold.Decode({}), warm.Decode({}));
  DecodingCountedSurface fresh;
  static_cast<RotatedSurfaceCode&>(fresh) = dynamic_cast<const RotatedSurfaceCode&>(encoding());
  MWPM reloaded(fresh, noise, id);
  EXPECT_EQ(fresh.requests, 0U);
  {
    std::ofstream invalid(root / "Topology.validation");
    invalid << "{}";
  }
  MWPM repaired(code, noise, id);
  EXPECT_EQ(code.requests, 1U);
  code.requests = 0;
  MWPM warmAgain(code, noise, id);
  EXPECT_EQ(code.requests, 0U);
}

////////////////////////////////////////////////////////////
/// @brief The topology validation record names the checksum of the published topology, no temporary file remains,
///        and a truncated topology is rebuilt from fault outcomes and validated again.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMRebuildsTruncatedTopology) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimTruncatedTopologyTest");

  LOGGING = Logging::NONE;
  RESET_CACHE = false;
  Encoding encoding("RotatedSurfaceCode(3)");
  Noise noise("Depolarizing[CircuitLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)");
  const std::string id = "TruncatedTopology";
  const PauliEigenstate init{{{0, 0}, {'Z', true}}};
  const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
  encoding().Initialize(
      {{id, {{{"I", {{0, 0}}}}}}}, {{init, {{observable, id}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
  DecodingCountedSurface code;
  static_cast<RotatedSurfaceCode&>(code) = dynamic_cast<const RotatedSurfaceCode&>(encoding());
  const auto root = BuildMWPMTopologyCacheRoot(code, noise, id, init, observable);
  const auto topologyPath = root / "Topology.bin";
  const auto RecordedChecksum = [&]() {
    std::ifstream validation(root / "Topology.validation");
    return nlohmann::json::parse(validation).at("checksum").get<std::uint64_t>();
  };

  MWPM cold(code, noise, id);
  EXPECT_EQ(RecordedChecksum(), TopologyChecksum(topologyPath));
  for (const auto& entry : std::filesystem::directory_iterator(root)) {
    EXPECT_EQ(entry.path().filename().string().find(".tmp-"), std::string::npos) << entry.path();
  }
  const auto validSize = std::filesystem::file_size(topologyPath);
  std::filesystem::resize_file(topologyPath, validSize / 2);
  code.requests = 0;
  MWPM repaired(code, noise, id);
  EXPECT_EQ(code.requests, 1U);
  EXPECT_EQ(std::filesystem::file_size(topologyPath), validSize);
  EXPECT_EQ(RecordedChecksum(), TopologyChecksum(topologyPath));
}

////////////////////////////////////////////////////////////
/// @brief The fault-outcome `.model` record names the checksum of its outcome file; a record whose checksum does
///        not match its outcomes, or a truncated outcome file, is rejected and the pair is rebuilt with a matching
///        checksum.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, FaultOutcomeCacheRebuildsMismatchedOrTruncatedPairs) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimFaultOutcomePairTest");

  LOGGING = Logging::NONE;
  RESET_CACHE = false;
  Noise noise("Depolarizing[CircuitLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)");
  const std::string id = "FaultOutcomePair";
  const PauliEigenstate init{{{0, 0}, {'Z', true}}};
  const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
  std::filesystem::path outcomesPath;
  // Each call uses a new encoding, so outcomes come from the cache files rather than an earlier object's memory.
  const auto LoadOutcomes = [&]() {
    Encoding encoding("RotatedSurfaceCode(3)");
    encoding().Initialize(
        {{id, {{{"I", {{0, 0}}}}}}}, {{init, {{observable, id}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    const auto& code = dynamic_cast<const ErrorCorrectionCodeBase&>(encoding());
    outcomesPath = BuildFaultOutcomeCachePath(code, noise, id, init, observable);
    return code.GetFaultOutcomes(noise, id).size();
  };
  const auto RecordedChecksum = [&]() {
    std::ifstream record(outcomesPath.string() + ".model");
    return nlohmann::json::parse(record).at("checksum").get<std::uint64_t>();
  };
  const auto FileChecksum = [&]() {
    std::ifstream outcomes(outcomesPath, std::ios::binary);
    return HashFnv1a64(outcomes);
  };

  const auto eventCount = LoadOutcomes();
  ASSERT_GT(eventCount, 0U);
  ASSERT_TRUE(std::filesystem::exists(outcomesPath));
  EXPECT_EQ(RecordedChecksum(), FileChecksum());

  {
    std::ifstream input(outcomesPath.string() + ".model");
    auto record = nlohmann::json::parse(input);
    record["checksum"] = record.at("checksum").get<std::uint64_t>() + 1;
    input.close();
    std::ofstream output(outcomesPath.string() + ".model");
    output << record.dump();
  }
  EXPECT_EQ(LoadOutcomes(), eventCount);
  EXPECT_EQ(RecordedChecksum(), FileChecksum());

  const auto validSize = std::filesystem::file_size(outcomesPath);
  std::filesystem::resize_file(outcomesPath, validSize - 1);
  EXPECT_EQ(LoadOutcomes(), eventCount);
  EXPECT_EQ(std::filesystem::file_size(outcomesPath), validSize);
  EXPECT_EQ(RecordedChecksum(), FileChecksum());
}

////////////////////////////////////////////////////////////
/// @brief Builds a distance-three memory circuit like those used in a fault simulation.
///
/// @param layout Memory layout identifier.
/// @return Initialized circuit without a constructed decoder.
////////////////////////////////////////////////////////////
static Circuit MakeDecodingMemoryCircuit(const std::string& layout) {
  return Circuit(
      layout, "Depolarizing[GateLevel]", {0.001, 0.001, 1}, "ChannelInfidelity(AVG)", "RotatedSurfaceCode(3)", {});
}

////////////////////////////////////////////////////////////
/// @brief Copies a circuit's surface code into a fixture that counts fault-outcome retrievals.
///
/// @param circuit Initialized circuit that owns the source surface code.
/// @param code Destination fixture.
////////////////////////////////////////////////////////////
static void CopyDecodingSurface(const Circuit& circuit, DecodingCountedSurface& code) {
  static_cast<RotatedSurfaceCode&>(code) = dynamic_cast<const RotatedSurfaceCode&>(circuit().encoding());
}

////////////////////////////////////////////////////////////
/// @brief Sampling and collation experiments of one state share its saved decoder setup.
///
/// Sampling holds every state's preparation and collation holds only one. Either
/// experiment must reuse the other's setup without regenerating fault outcomes.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSetupIsSharedAcrossAggregateAndSingleStateExperiments) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimSharedSetupTest");
  LOGGING = Logging::NONE;
  RESET_CACHE = false;
  const Circuit aggregate = MakeDecodingMemoryCircuit("Memory(AVG)");

  DecodingCountedSurface sampling;
  CopyDecodingSurface(aggregate, sampling);
  const MWPM samplingDecoder(sampling, aggregate().noise, "Memory(+X)");
  EXPECT_EQ(sampling.requests, 1U);

  const Circuit plusX = MakeDecodingMemoryCircuit("Memory(+X)");
  DecodingCountedSurface collation;
  CopyDecodingSurface(plusX, collation);
  const MWPM collationDecoder(collation, plusX().noise, "Memory(+X)");
  EXPECT_EQ(collation.requests, 0U) << "collation must reuse the setup saved by sampling";

  const Circuit minusX = MakeDecodingMemoryCircuit("Memory(-X)");
  DecodingCountedSurface firstSingle;
  CopyDecodingSurface(minusX, firstSingle);
  const MWPM firstSingleDecoder(firstSingle, minusX().noise, "Memory(-X)");
  EXPECT_EQ(firstSingle.requests, 1U);

  DecodingCountedSurface laterAggregate;
  CopyDecodingSurface(aggregate, laterAggregate);
  const MWPM laterAggregateDecoder(laterAggregate, aggregate().noise, "Memory(-X)");
  EXPECT_EQ(laterAggregate.requests, 0U) << "a later sampling run must reuse the setup saved by collation";
}

////////////////////////////////////////////////////////////
/// @brief Workers that start together share one setup build.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMConcurrentWorkersShareOneSetupBuild) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimConcurrentSetupTest");
  LOGGING = Logging::NONE;
  RESET_CACHE = false;
  const std::size_t workerCount = 8;
  const Circuit source = MakeDecodingMemoryCircuit("Memory(+X)");
  std::vector<Circuit> circuits(workerCount, source);
  std::vector<DecodingCountedSurface> codes(workerCount);
  std::atomic<std::size_t> failures{0};
  std::vector<std::thread> workers;
  for (std::size_t index = 0; index < workerCount; ++index) {
    CopyDecodingSurface(circuits[index], codes[index]);
  }
  for (std::size_t index = 0; index < workerCount; ++index) {
    workers.emplace_back([&, index]() {
      try {
        const MWPM decoder(codes[index], circuits[index]().noise, "Memory(+X)");
      } catch (const std::exception&) {
        ++failures;
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  EXPECT_EQ(failures.load(), 0U);
  std::size_t requests = 0;
  for (const auto& code : codes) {
    requests += code.requests;
  }
  EXPECT_EQ(requests, 1U);
}

////////////////////////////////////////////////////////////
/// @struct DecodingEditableSurface
/// @brief Distance-three surface code that exposes the model fields a saved setup depends on.
////////////////////////////////////////////////////////////
struct DecodingEditableSurface : DecodingCountedSurface {
    using EncodingBase::encodedCircuit;
    using EncodingBase::encodedIdealInitalizationStates;
    using ErrorCorrectionCodeBase::detectors;
};

////////////////////////////////////////////////////////////
/// @brief A saved setup's label follows real model changes and ignores other states.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSetupLabelTracksOnlyThisStatesModel) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimSetupLabelTest");
  LOGGING = Logging::NONE;
  RESET_CACHE = false;
  const PauliEigenstate plusX{{{0, 0}, {'X', true}}};
  const PauliEigenstate minusX{{{0, 0}, {'X', false}}};
  const Circuit aggregate = MakeDecodingMemoryCircuit("Memory(AVG)");
  const Noise& noise = aggregate().noise;
  DecodingEditableSurface code;
  CopyDecodingSurface(aggregate, code);
  const std::string label = code.GetFaultCalibrationIdentity(noise, {plusX});

  const Circuit single = MakeDecodingMemoryCircuit("Memory(+X)");
  DecodingCountedSurface singleCode;
  CopyDecodingSurface(single, singleCode);
  EXPECT_EQ(singleCode.GetFaultCalibrationIdentity(single().noise, {plusX}), label);

  DecodingEditableSurface edited = code;
  edited.encodedIdealInitalizationStates.at(minusX) = code.encodedIdealInitalizationStates.at(plusX);
  EXPECT_EQ(edited.GetFaultCalibrationIdentity(noise, {plusX}), label) << "another state's preparation is irrelevant";
  EXPECT_NE(edited.GetFaultCalibrationIdentity(noise, {minusX}), code.GetFaultCalibrationIdentity(noise, {minusX}));

  edited = code;
  edited.encodedIdealInitalizationStates.at(plusX) = code.encodedIdealInitalizationStates.at(minusX);
  EXPECT_NE(edited.GetFaultCalibrationIdentity(noise, {plusX}), label) << "this state's preparation matters";

  edited = code;
  edited.encodedCircuit.front().front().pop_back();
  EXPECT_NE(edited.GetFaultCalibrationIdentity(noise, {plusX}), label) << "the circuit matters";

  const Circuit otherNoise(
      "Memory(AVG)",
      "Depolarizing[GateLevel(1)]",
      {0.001, 0.001, 1},
      "ChannelInfidelity(AVG)",
      "RotatedSurfaceCode(3)",
      {});
  EXPECT_NE(code.GetFaultCalibrationIdentity(otherNoise().noise, {plusX}), label) << "the fault sites matter";

  {
    const MWPM cold(code, noise, "Memory(+X)");
    EXPECT_EQ(code.requests, 1U);
    EXPECT_EQ(code.GetFaultCalibrationIdentity(noise, {plusX}), label) << "training must not change the label";
  }
  code.requests = 0;
  {
    const MWPM warm(code, noise, "Memory(+X)");
    EXPECT_EQ(code.requests, 0U);
  }
  code.detectors.push_back(MakeLatticeDetector(200, 200, 0));
  {
    const MWPM rebuilt(code, noise, "Memory(+X)");
    EXPECT_EQ(code.requests, 1U) << "a topology without a registered detector must be rebuilt";
  }
}

////////////////////////////////////////////////////////////
/// @struct DecodingCalibrationSurface
/// @brief Distance-three surface code that counts fault-outcome requests and exposes calibration references.
////////////////////////////////////////////////////////////
struct DecodingCalibrationSurface : RotatedSurfaceCode {
    ////////////////////////////////////////////////////////////
    /// @brief Constructs the distance-three test code.
    ////////////////////////////////////////////////////////////
    DecodingCalibrationSurface() : RotatedSurfaceCode("3") {
    }

    using ErrorCorrectionCodeBase::MakeFaultCalibrationReference;

    ////////////////////////////////////////////////////////////
    /// @brief Number of fault-outcome provider requests.
    ////////////////////////////////////////////////////////////
    mutable std::size_t requests = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Counts provider calls without changing the returned calibration.
    ///
    /// @param noise Initialized localized noise model.
    /// @param id Circuit/readout identifier.
    /// @param mode Calibration policy forwarded to the surface code.
    /// @return Ordinary calibrated fault outcomes.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& id,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const override {
      ++requests;
      return RotatedSurfaceCode::GetFaultOutcomes(noise, id, mode);
    }
};

////////////////////////////////////////////////////////////
/// @brief Surface calibration and warm MWPM graphs are independent of the execution backend.
///
/// Covers noisy/ideal preparation and readout, Z/Y preparations, and fidelity/projector
/// contexts. Cold outcomes, graph weights and corrections must match the stabilizer
/// baseline; calibration must preserve the live circuit and preparation identity.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, SurfaceCalibrationIsIndependentOfExecutionBackend) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimCrossBackendCalibrationTest");
  LOGGING = Logging::NONE;

  for (const bool noisy : {false, true}) {
    for (const char axis : {'Z', 'Y'}) {
      for (const bool fidelity : {false, true}) {
        const std::string id = "BackendCalibration" + std::string(1, axis) + (noisy ? "Noisy" : "Ideal") +
            (fidelity ? "Fidelity" : "Projector");
        const PauliEigenstate init{{{0, 0}, {axis, true}}};
        const PauliOperator observable = (fidelity ? PauliOperator{false, {}} : PauliOperator{false, {{{0, 0}, axis}}});
        std::vector<FaultEvent> baselineEvents;
        DecoderDiagnostic baselineGraph;
        std::vector<QubitPauliCorrections> baselineFlips;
        std::vector<FaultOutcome> baselineClean;
        std::filesystem::path baselineRoot;
        for (const std::string backend : {"StabilizerState", "FrameFactoredStateVector", "StateVector"}) {
          SCOPED_TRACE(id + "/" + backend);
          RESET_CACHE = true;
          Encoding encoding("RotatedSurfaceCode(3)");
          Noise noise("Depolarizing[CircuitLevel(1)]", {0.001, 0.001, 1}, "ChannelInfidelity(WRST)");
          CircuitLayout layout{{{"I", {{0, 0}}}}};
          if (noisy) {
            layout.insert(
                layout.begin(),
                InstructionCycle{{INITIALIZATION_OPERATIONS.at("+" + std::string(1, axis)), {QubitCoordinates{0, 0}}}});
            layout.push_back(InstructionCycle{{"M" + std::string(1, axis), {QubitCoordinates{0, 0}}}});
          }
          encoding().Initialize({{id, layout}}, {{init, {{observable, id}}}}, noise, noisy, noisy, backend);
          noise.localization().Initialize(encoding, noise);
          noise.localization().ConstructNoiseMap(encoding, noise);
          DecodingCalibrationSurface code;
          static_cast<RotatedSurfaceCode&>(code) = dynamic_cast<const RotatedSurfaceCode&>(encoding());
          const auto body = code.GetEncodedCircuit();
          const auto identity = code.GetFaultCalibrationIdentity(noise, {init});
          const auto reference = code.MakeFaultCalibrationReference(noise, init);
          EXPECT_EQ(typeid(reference()), typeid(StabilizerState));
          EXPECT_EQ(code.GetEncodedCircuit(), body);
          EXPECT_EQ(code.GetFaultCalibrationIdentity(noise, {init}), identity);

          if (backend != "StabilizerState") {
            RESET_CACHE = false;
            MWPM crossBackendWarm(code, noise, id);
            EXPECT_EQ(code.requests, 0U) << "A different execution backend must reuse the calibrated graph";
            EXPECT_TRUE(crossBackendWarm.Decode({}).empty());
            RESET_CACHE = true;
          }

          const auto root = BuildMWPMTopologyCacheRoot(code, noise, id, init, observable);
          // Exercise ordinary decoder construction before diagnostic calibration
          // calls bind additional reference probes or measurement metadata.
          std::filesystem::remove(root / "Topology.bin");
          std::filesystem::remove(root / "Topology.validation");
          MWPM cold(code, noise, id);
          RESET_CACHE = false;
          const auto events = code.GetFaultOutcomes(noise, id);
          ASSERT_FALSE(events.empty());
          DecoderDiagnostic graph;
          EXPECT_TRUE(cold.DecodeWithDiagnostics({}, graph).empty());
          std::vector<QubitPauliCorrections> flips;
          for (const auto& event : events) {
            for (const auto& outcome : event.outcomes) {
              flips.push_back(cold.Decode(outcome.detectors));
            }
          }

          code.requests = 0;
          MWPM warm(code, noise, id);
          EXPECT_EQ(code.requests, 0U);
          std::size_t index = 0;
          for (const auto& event : events) {
            for (const auto& outcome : event.outcomes) {
              EXPECT_EQ(warm.Decode(outcome.detectors), flips[index++]);
            }
          }
          const auto clean = code.ComputeFaultConfigurationOutcomes({}, noise, init, observable);

          if (backend == "StabilizerState") {
            baselineEvents = events;
            baselineGraph = graph;
            baselineFlips = flips;
            baselineClean = clean;
            baselineRoot = root;
          } else {
            EXPECT_EQ(root, baselineRoot);
            ASSERT_EQ(events.size(), baselineEvents.size());
            for (std::size_t i = 0; i < events.size(); ++i) {
              EXPECT_EQ(events[i].circuitLocation, baselineEvents[i].circuitLocation);
              EXPECT_EQ(events[i].faultOperationType, baselineEvents[i].faultOperationType);
              ASSERT_EQ(events[i].outcomes.size(), baselineEvents[i].outcomes.size());
              for (std::size_t j = 0; j < events[i].outcomes.size(); ++j) {
                const auto& actual = events[i].outcomes[j];
                const auto& expected = baselineEvents[i].outcomes[j];
                EXPECT_DOUBLE_EQ(actual.probability, expected.probability);
                EXPECT_EQ(actual.detectors, expected.detectors);
                EXPECT_EQ(actual.observables, expected.observables);
                EXPECT_EQ(actual.branchId, expected.branchId);
              }
            }
            EXPECT_EQ(graph.detectors, baselineGraph.detectors);
            ASSERT_EQ(graph.edges.size(), baselineGraph.edges.size());
            for (std::size_t i = 0; i < graph.edges.size(); ++i) {
              EXPECT_EQ(graph.edges[i].first, baselineGraph.edges[i].first);
              EXPECT_EQ(graph.edges[i].second, baselineGraph.edges[i].second);
              EXPECT_DOUBLE_EQ(graph.edges[i].weight, baselineGraph.edges[i].weight);
              EXPECT_EQ(graph.edges[i].operationLabels, baselineGraph.edges[i].operationLabels);
              EXPECT_EQ(graph.edges[i].syntheticBoundary, baselineGraph.edges[i].syntheticBoundary);
            }
            EXPECT_EQ(flips, baselineFlips);
            ASSERT_EQ(clean.size(), baselineClean.size());
            for (std::size_t i = 0; i < clean.size(); ++i) {
              EXPECT_DOUBLE_EQ(clean[i].probability, baselineClean[i].probability);
              EXPECT_EQ(clean[i].detectors, baselineClean[i].detectors);
              EXPECT_EQ(clean[i].observables, baselineClean[i].observables);
            }
          }

          EXPECT_EQ(code.GetEncodedCircuit(), body);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief MWPM returns the exact two-detector correction without retaining syndrome state between calls.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMTwoDetectorOutcomeReturnsLogicalFlip) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  Detector detectorB{{QubitCoordinates{1, 0}, {0}}};
  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, "I", {QubitCoordinates{0, 0}}};
  faultEvent.outcomes.push_back({0.1, {detectorA, detectorB}, {{QubitCoordinates{0}, {'Z'}}}});

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"MWPM"});
  decoding.Initialize({faultEvent}, noise);

  EXPECT_TRUE(decoding.Decode({}).at("MWPM").empty());
  const auto result = decoding.Decode({detectorA, detectorB});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_EQ(result.at("MWPM").size(), 1u);
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'Z'});
  EXPECT_TRUE(decoding.Decode({}).at("MWPM").empty());
  EXPECT_EQ(decoding.Decode({detectorB, detectorA}), result);
  EXPECT_EQ(decoding.Decode({detectorA, detectorB}), result);
}

////////////////////////////////////////////////////////////
/// @brief Correlated Calderbank-Shor-Steane (CSS) outcomes retain both families in one joint graph.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMProjectsCorrelatedOutcomeByDetectorFamily) {
  Detector xCheckDetector{{QubitCoordinates{0, 0}, {0}}};
  xCheckDetector.family = DetectorFamily::X_CHECK;
  Detector zCheckDetector{{QubitCoordinates{0, 0}, {0}}};
  zCheckDetector.family = DetectorFamily::Z_CHECK;

  FaultEvent faultEvent;
  faultEvent.faultOperationType = "Y";
  faultEvent.circuitLocation = {0, "I", {QubitCoordinates{0, 0}}};
  faultEvent.outcomes.push_back({0.1, {xCheckDetector, zCheckDetector}, {{QubitCoordinates{0}, {'X', 'Z'}}}});

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"MWPM"});
  decoding.Initialize({faultEvent}, noise);

  const auto xFamilyResult = decoding.Decode({xCheckDetector}).at("MWPM");
  ASSERT_TRUE(xFamilyResult.contains(QubitCoordinates{0}));
  EXPECT_EQ(xFamilyResult.at(QubitCoordinates{0}), std::vector<char>{'Z'});

  const auto zFamilyResult = decoding.Decode({zCheckDetector}).at("MWPM");
  ASSERT_TRUE(zFamilyResult.contains(QubitCoordinates{0}));
  EXPECT_EQ(zFamilyResult.at(QubitCoordinates{0}), std::vector<char>{'X'});

  const auto correlatedResult = decoding.Decode({xCheckDetector, zCheckDetector}).at("MWPM");
  ASSERT_TRUE(correlatedResult.contains(QubitCoordinates{0}));
  EXPECT_EQ(correlatedResult.at(QubitCoordinates{0}), (std::vector<char>{'X', 'Z'}));
}

////////////////////////////////////////////////////////////
/// @brief Common-origin X/Z evidence respects mutually exclusive channel labels.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMCorrelatedMatchingPrefersCommonOriginChannelState) {
  const QubitCoordinates physicalQubit{0, 0};
  const QubitCoordinates logicalQubit{0};
  Detector xCheckDetector{{physicalQubit, {0}}};
  xCheckDetector.family = DetectorFamily::X_CHECK;
  Detector zCheckDetector{{physicalQubit, {0}}};
  zCheckDetector.family = DetectorFamily::Z_CHECK;

  const auto MakeEvent =
      [&](const std::string& operationLabel, const std::vector<Detector>& detectors, const bool flipsLogical) {
        FaultEvent event;
        event.faultOperationType = operationLabel;
        event.circuitLocation = {0, "I", {physicalQubit}};
        event.outcomes.push_back(
            {1.0, detectors, flipsLogical ? QubitPauliCorrections{{logicalQubit, {'X'}}} : QubitPauliCorrections{}, 0});
        return event;
      };

  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.01, 0.01, 1});
  InitializeDecoderNoiseSchedule(encoding, noise, {physicalQubit});

  Decoding decoding({"MWPM"});
  decoding.Initialize(
      {
          MakeEvent("X", {xCheckDetector}, false),
          MakeEvent("Z", {zCheckDetector}, false),
          MakeEvent("Y", {xCheckDetector, zCheckDetector}, true),
      },
      noise);

  const auto result = decoding.Decode({xCheckDetector, zCheckDetector}).at("MWPM");
  ASSERT_TRUE(result.contains(logicalQubit));
  EXPECT_EQ(result.at(logicalQubit), std::vector<char>{'X'});
}

////////////////////////////////////////////////////////////
/// @brief Alternative operation labels at one location are mutually exclusive.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSumsMutuallyExclusiveLabelsAtOneLocation) {
  const QubitCoordinates firstPhysicalQubit{0, 0};
  const QubitCoordinates secondPhysicalQubit{0, 1};
  const QubitCoordinates logicalQubit{0};
  const Detector detector{{firstPhysicalQubit, {0}}};

  const auto MakeEvent = [&detector, &logicalQubit](
                             const CircuitLocation& location,
                             const std::string& operationLabel,
                             const bool producesDetector,
                             const bool flipsLogical) {
    FaultEvent event;
    event.faultOperationType = operationLabel;
    event.circuitLocation = location;
    event.outcomes.push_back(
        {1.0,
         producesDetector ? std::vector<Detector>{detector} : std::vector<Detector>{},
         flipsLogical ? QubitPauliCorrections{{logicalQubit, {'X'}}} : QubitPauliCorrections{},
         0});
    return event;
  };

  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.01, 0.01, 1});
  InitializeDecoderNoiseSchedule(encoding, noise, {firstPhysicalQubit, secondPhysicalQubit});

  const CircuitLocation firstLocation{0, "I", {firstPhysicalQubit}};
  const CircuitLocation secondLocation{0, "I", {secondPhysicalQubit}};
  Decoding decoding({"MWPM"});
  decoding.Initialize(
      {
          MakeEvent(firstLocation, "X", true, true),
          MakeEvent(firstLocation, "Y", true, true),
          MakeEvent(firstLocation, "Z", false, false),
          MakeEvent(secondLocation, "X", true, false),
          MakeEvent(secondLocation, "Y", false, false),
          MakeEvent(secondLocation, "Z", false, false),
      },
      noise);

  const auto result = decoding.Decode({detector}).at("MWPM");
  ASSERT_TRUE(result.contains(logicalQubit));
  EXPECT_EQ(result.at(logicalQubit), std::vector<char>{'X'});
}

////////////////////////////////////////////////////////////
/// @brief Multi-detector decompositions carry logical parity once.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMMultiDetectorOutcomeDoesNotCancelLogicalParity) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  Detector detectorB{{QubitCoordinates{1, 0}, {0}}};
  Detector detectorC{{QubitCoordinates{10, 0}, {0}}};
  Detector detectorD{{QubitCoordinates{11, 0}, {0}}};
  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, "I", {QubitCoordinates{0, 0}}};
  faultEvent.outcomes.push_back({0.1, {detectorA, detectorB, detectorC, detectorD}, {{QubitCoordinates{0}, {'Z'}}}});

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"MWPM"});
  decoding.Initialize({faultEvent}, noise);

  const auto result = decoding.Decode({detectorA, detectorB, detectorC, detectorD});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}))
      << "Logical parity on every decomposed pair toggles twice for a four-detector fault.";
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'Z'});
}

////////////////////////////////////////////////////////////
/// @brief After each strength change, refreshed MWPM weights and corrections match a freshly built decoder in both
/// contexts, and refresh logs nothing.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMRefreshDecoderWeightsMatchesFreshDecoder) {
  for (const std::string scheme : {"RotatedSurfaceCode(3)", "SteaneCode(1|3)"}) {
    SCOPED_TRACE(scheme);
    const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimDecodingRefreshTest");
    RESET_CACHE = true;
    LOGGING = Logging::NONE;

    const std::string circuitId = "MWPMRefreshDecoderWeights";
    const std::string otherId = "MWPMRefreshOtherContext";
    std::unordered_map<std::string, CircuitLayout> circuitLayouts;
    circuitLayouts[circuitId] = {{{"I", {QubitCoordinates{0, 0}}}}};
    circuitLayouts[otherId] = circuitLayouts[circuitId];

    const PauliEigenstate initialization{{QubitCoordinates{0, 0}, {'Z', true}}};
    const PauliOperator observable{false, {{QubitCoordinates{0, 0}, 'Z'}}};
    CircuitConfigurationMap initializationObservableConfigs;
    initializationObservableConfigs[initialization].push_back({observable, circuitId});
    initializationObservableConfigs[initialization].push_back({observable, otherId});

    Encoding encoding(scheme);
    Noise noise("Depolarizing[CircuitLevel]", {0.001, 0.01, 2});
    encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);

    Decoding decoding({"MWPM"});
    ASSERT_NO_THROW(decoding.Initialize(encoding, noise, circuitId));
    const auto beforeRefresh = decoding.Decode({});
    EXPECT_EQ(decoding.DecodeWithContext(encoding(), noise, otherId, {}), beforeRefresh);

    noise.localization().UpdateNoiseParameter(0.005, 0);
    noise.localization().ConstructNoiseMap(encoding, noise);
    EXPECT_NO_THROW(decoding.RefreshDecoderWeights(encoding, noise, circuitId));

    const auto afterRefresh = decoding.Decode({});
    EXPECT_EQ(afterRefresh, beforeRefresh);

    std::vector<std::vector<Detector>> probes{{}};
    for (const auto& event : encoding().GetFaultOutcomes(noise, circuitId)) {
      for (const auto& outcome : event.outcomes) {
        if (!outcome.detectors.empty()) {
          probes.push_back(outcome.detectors);
        }
        if (probes.size() >= 8) {
          break;
        }
      }
      if (probes.size() >= 8) {
        break;
      }
    }
    ASSERT_GT(probes.size(), 1U);
    RESET_CACHE = false;
    for (const double strength : {0.001, 0.009, 0.0, 0.005}) {
      noise.localization().UpdateNoiseParameter(strength, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      const auto logging = LOGGING;
      LOGGING = Logging::INFO;
      testing::internal::CaptureStdout();
      decoding.RefreshDecoderWeights(encoding, noise, circuitId);
      (void)decoding.DecodeWithContext(encoding(), noise, circuitId, {});
      (void)decoding.DecodeWithContext(encoding(), noise, otherId, {});
      const auto refreshLog = testing::internal::GetCapturedStdout();
      LOGGING = logging;
      EXPECT_EQ(refreshLog.find("MWPM:"), std::string::npos) << refreshLog;
      Decoding fresh({"MWPM"});
      fresh.Initialize(encoding, noise, circuitId);
      std::map<std::string, DecoderDiagnostic> actual;
      std::map<std::string, DecoderDiagnostic> expected;
      decoding.SetDiagnosticOutput(&actual);
      fresh.SetDiagnosticOutput(&expected);
      for (const auto& defects : probes) {
        EXPECT_EQ(decoding.DecodeWithContext(encoding(), noise, circuitId, defects), fresh.Decode(defects));
        const auto& a = actual.at("MWPM");
        const auto& b = expected.at("MWPM");
        ASSERT_EQ(a.edges.size(), b.edges.size());
        EXPECT_EQ(a.singleFaultLift, b.singleFaultLift);
        for (std::size_t i = 0; i < a.edges.size(); ++i) {
          EXPECT_EQ(a.edges[i].first, b.edges[i].first);
          EXPECT_EQ(a.edges[i].second, b.edges[i].second);
          EXPECT_EQ(a.edges[i].selected, b.edges[i].selected);
          EXPECT_DOUBLE_EQ(a.edges[i].weight, b.edges[i].weight);
        }
        EXPECT_EQ(
            decoding.DecodeWithContext(encoding(), noise, otherId, defects),
            fresh.DecodeWithContext(encoding(), noise, otherId, defects));
      }
      decoding.SetDiagnosticOutput(nullptr);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief MWPM fault training retains every two-qubit support used across a channel range.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMRefreshCoversAmplitudeDampingSupportAcrossConfiguredRange) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimAmplitudeDampingMwpmRangeTest");
  RESET_CACHE = true;
  LOGGING = Logging::NONE;

  const std::string circuitIdentifier = "Memory(+Z)";
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitIdentifier, {{{"I", {QubitCoordinates{0, 0}}}}}}};
  const PauliEigenstate initialization;
  const PauliOperator observable{false, {{QubitCoordinates{0, 0}, 'Z'}}};
  const CircuitConfigurationMap initializationObservableConfigs = {{initialization, {{observable, circuitIdentifier}}}};

  Encoding encoding("RepetitionCode(X|2)");
  Noise noise("AmplitudeDamping[CircuitLevel(1)]", {1e-5, 1e-2, 3});
  encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().UpdateNoiseParameter(1e-2, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);

  Decoding decoding({"MWPM"});
  ASSERT_NO_THROW(decoding.Initialize(encoding, noise, circuitIdentifier));

  for (const double noiseParameter : {1e-5, std::sqrt(1e-7), 1e-2}) {
    noise.localization().UpdateNoiseParameter(noiseParameter, 0);
    noise.localization().ConstructNoiseMap(encoding, noise);
    EXPECT_NO_THROW(decoding.RefreshDecoderWeights(encoding, noise, circuitIdentifier));
  }
}

////////////////////////////////////////////////////////////
/// @brief MWPM two-qubit fault tables match the operations sampled by directly computed channels.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMTwoQubitTopologyUsesDirectlyComputedChannelSupport) {
  const std::string circuitIdentifier = "Memory(+Z)";
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitIdentifier, {{{"I", {QubitCoordinates{0, 0}}}}}}};
  const PauliEigenstate initialization;
  const PauliOperator observable{false, {{QubitCoordinates{0, 0}, 'Z'}}};
  const CircuitConfigurationMap initializationObservableConfigs = {{initialization, {{observable, circuitIdentifier}}}};
  const std::vector<double> noiseParameters = {1e-5, std::sqrt(1e-7), 1e-2};

  for (const std::string channelName : {"Depolarizing(X:1|Y:1|Z:20)", "PauliTwirling(AmplitudeDamping)"}) {
    SCOPED_TRACE(channelName);
    const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimDirectChannelSupportMwpmTest");
    RESET_CACHE = true;
    LOGGING = Logging::NONE;

    Encoding encoding("RepetitionCode(X|2)");
    Noise noise(channelName + "[CircuitLevel(1)]", {1e-5, 1e-2, 3});
    encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().UpdateNoiseParameter(1e-2, 0);
    noise.localization().ConstructNoiseMap(encoding, noise);

    const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
    const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
    ASSERT_EQ(localizedSchedule.size(), localizedMultipliers.size());
    std::size_t twoQubitSiteCount = 0;
    for (std::size_t siteIndex = 0; siteIndex < localizedSchedule.size(); ++siteIndex) {
      const auto& [circuitLocation, channelIndex] = localizedSchedule[siteIndex];
      const int channelQubitArity = FaultOutcomeChannelArity(noise, circuitLocation);
      if (channelQubitArity != 2) {
        continue;
      }
      ++twoQubitSiteCount;
      const auto& channel = noise.GetChannel(channelIndex);
      ASSERT_TRUE(channel().ComputesQuasiDistributionDirectly(2));
      std::set<std::string> sampledLabels;
      for (const double noiseParameter : noiseParameters) {
        const double physicalMetricValue =
            (noise.RelativePhysicalMetricValues() ? (localizedMultipliers[siteIndex] * noiseParameter)
                                                  : localizedMultipliers[siteIndex]);
        const double channelInfidelity =
            channel().ResolveChannelInfidelity(physicalMetricValue, 2, noise.GetPhysicalMetric());
        for (const auto& [label, probability] : channel().GetSamplingDistribution(channelInfidelity, 2, 0.0)) {
          if (label != "I" && probability > 0.0) {
            sampledLabels.insert(label);
          }
        }
      }
      const auto tableLabels =
          FaultOutcomeOperationLabels(noise, circuitLocation, channelIndex, localizedMultipliers[siteIndex], 1e-2);
      EXPECT_EQ(std::set<std::string>(tableLabels.begin(), tableLabels.end()), sampledLabels);
    }
    EXPECT_GT(twoQubitSiteCount, 0U);

    Decoding decoding({"MWPM"});
    ASSERT_NO_THROW(decoding.Initialize(encoding, noise, circuitIdentifier));
    for (const double noiseParameter : noiseParameters) {
      noise.localization().UpdateNoiseParameter(noiseParameter, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      EXPECT_NO_THROW(decoding.RefreshDecoderWeights(encoding, noise, circuitIdentifier));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Verifies MWPM uses active localized probabilities and rejects incomplete topology.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMUsesActiveLocalizedProbabilitiesAndRejectsIncompleteTopology) {
  const std::string noiseFilename = "test_mwpm_active_localized_probabilities.json";
  WriteTestNoiseConfigFile(
      noiseFilename,
      R"json({
  "useTwoQubitChannels": false,
  "relativePhysicalMetricValues": false,
  "logicalNoise": {
    "gates": "ALL",
    "initialization": false,
    "measurement": false
  },
  "physicalNoise": [
    {
      "gateType": "H",
      "channel": "Depolarizing(X:1|Y:0|Z:0)",
      "channelInfidelity": 0.001
    },
    {
      "gateType": "X",
      "channel": "Depolarizing(X:1|Y:0|Z:0)",
      "channelInfidelity": 0.1
    }
  ]
})json");

  const QubitCoordinates firstQubit{0, 0};
  const QubitCoordinates secondQubit{0, 1};
  const std::string circuitIdentifier = "MWPMHeterogeneousProbabilities";
  const CircuitLayout circuitLayout = {{{"H", {firstQubit}}, {"X", {secondQubit}}}};
  const PauliEigenstate initialization{{firstQubit, {'Z', true}}, {secondQubit, {'Z', true}}};
  const PauliOperator observable{false, {{firstQubit, 'Z'}, {secondQubit, 'Z'}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {{circuitIdentifier, circuitLayout}};
  const CircuitConfigurationMap initializationObservableConfigs = {{initialization, {{observable, circuitIdentifier}}}};

  Encoding encoding("None");
  Noise noise(noiseFilename, {0.001, 0.1, 2}, "ChannelInfidelity(WRST)");
  encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);

  const Detector detector{{firstQubit, {0}}};
  FaultEvent emptyParityEvent;
  emptyParityEvent.faultOperationType = "X";
  emptyParityEvent.circuitLocation = {0, "H", {firstQubit}};
  emptyParityEvent.outcomes.push_back({1.0, {detector}, {}});

  FaultEvent logicalParityEvent;
  logicalParityEvent.faultOperationType = "X";
  logicalParityEvent.circuitLocation = {0, "X", {secondQubit}};
  logicalParityEvent.outcomes.push_back({1.0, {detector}, {{QubitCoordinates{0}, {'X'}}}});

  Decoding incompleteDecoding({"MWPM"});
  EXPECT_THROW(incompleteDecoding.Initialize({emptyParityEvent}, noise), std::runtime_error);

  Decoding decoding({"MWPM"});
  ASSERT_NO_THROW(decoding.Initialize({emptyParityEvent, logicalParityEvent}, noise));

  const auto result = decoding.Decode({detector});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});

  std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);
}

////////////////////////////////////////////////////////////
/// @brief Verifies MWPM uses configured sampling likelihoods for amplitude damping.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMUsesConfiguredSamplingLikelihoodsForAmplitudeDamping) {
  const QubitCoordinates physicalQubit{0, 0};
  const QubitCoordinates logicalQubit{0};
  const Detector detector{{physicalQubit, {0}}};
  const CircuitLocation location{0, "I", {physicalQubit}};

  const auto MakeEvent = [&](const std::string& operation, const bool flipsLogical) {
    FaultEvent event;
    event.faultOperationType = operation;
    event.circuitLocation = location;
    event.outcomes.push_back(
        {1.0, {detector}, flipsLogical ? QubitPauliCorrections{{logicalQubit, {'X'}}} : QubitPauliCorrections{}});
    return event;
  };

  Encoding encoding("None");
  Noise noise("AmplitudeDamping[GateLevel]", {0.01, 0.1, 2});
  InitializeDecoderNoiseSchedule(encoding, noise, {physicalQubit});

  Decoding decoding({"MWPM"});
  ASSERT_NO_THROW(decoding.Initialize(
      {
          MakeEvent("X", true),
          MakeEvent("Y", true),
          MakeEvent("Z", false),
          MakeEvent("RZ", false),
      },
      noise));

  const auto result = decoding.Decode({detector});
  ASSERT_TRUE(result.contains("MWPM"));
  EXPECT_FALSE(result.at("MWPM").contains(logicalQubit));
}

////////////////////////////////////////////////////////////
/// @brief MWPM retains the configured Clifford label even when competing Pauli columns exist.
///
/// The channel is StochasticStabilizer(1|i) with the smallest index i below 64 whose one-qubit sampling
/// distribution gives positive probability to a label other than I, X, Y and Z.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMUsesLiteralPriorForStochasticCliffordNoise) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimMwpmStochasticCliffordPriorTest");

  const QubitCoordinates physicalQubit{0, 0};
  const QubitCoordinates logicalQubit{0};
  const Detector detector{{physicalQubit, {0}}};
  const CircuitLocation location{0, "I", {physicalQubit}};

  ////////////////////////////////////////////////////////////
  /// @brief Returns whether an operation label is neither the identity nor a Pauli.
  ////////////////////////////////////////////////////////////
  const auto IsNonPauliLabel = [](const std::string& operationLabel) {
    return (operationLabel != "I") && (operationLabel != "X") && (operationLabel != "Y") && (operationLabel != "Z");
  };
  constexpr std::size_t maxStochasticIndices = 64;
  std::string noiseScheme;
  for (std::size_t index = 0; (index < maxStochasticIndices) && noiseScheme.empty(); ++index) {
    const std::string candidateScheme = "StochasticStabilizer(1|" + std::to_string(index) + ")[GateLevel]";
    const Noise candidate(candidateScheme, {0.001, 0.001, 1}, "ChannelInfidelity(WRST)");
    for (std::size_t channelIndex = 0; channelIndex < candidate.GetChannelCount(); ++channelIndex) {
      for (const auto& [operationLabel, probability] :
           candidate.GetChannel(channelIndex)().GetSamplingDistribution(0.001, 1, 0.0)) {
        if ((probability > 0.0) && IsNonPauliLabel(operationLabel)) {
          noiseScheme = candidateScheme;
        }
      }
    }
  }
  ASSERT_FALSE(noiseScheme.empty()) << "No StochasticStabilizer(1|<index>) below index " << maxStochasticIndices
                                    << " samples a non-Pauli Clifford label";

  Encoding encoding("None");
  Noise noise(noiseScheme, {0.001, 0.001, 1}, "ChannelInfidelity(WRST)");
  InitializeDecoderNoiseSchedule(encoding, noise, {physicalQubit});
  noise.localization().UpdateNoiseParameter(0.001, 0);
  noise.localization().ConstructNoiseMap(encoding, noise);

  const auto& localizedSchedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_FALSE(localizedSchedule.empty());
  const std::size_t stochasticChannelIndex = localizedSchedule.front().second;
  const auto& physicalDistribution = noise.GetChannel(stochasticChannelIndex)().GetSamplingDistribution(0.001, 1, 0.0);
  std::string activeCliffordLabel;
  for (const auto& [operationLabel, probability] : physicalDistribution) {
    if ((probability > 0.0) && IsNonPauliLabel(operationLabel)) {
      activeCliffordLabel = operationLabel;
      break;
    }
  }
  ASSERT_FALSE(activeCliffordLabel.empty());
  ASSERT_FALSE(activeCliffordLabel == "X" || activeCliffordLabel == "Y" || activeCliffordLabel == "Z");

  const auto MakeEvent = [&](const std::string& operationLabel, const bool flipsLogical) {
    FaultEvent event;
    event.faultOperationType = operationLabel;
    event.circuitLocation = location;
    event.outcomes.push_back(
        {1.0, {detector}, flipsLogical ? QubitPauliCorrections{{logicalQubit, {'X'}}} : QubitPauliCorrections{}, 0});
    return event;
  };

  Decoding decoding({"MWPM"});
  decoding.Initialize(
      {
          MakeEvent(activeCliffordLabel, true),
          MakeEvent("X", false),
          MakeEvent("Y", false),
          MakeEvent("Z", false),
      },
      noise);

  const auto result = decoding.Decode({detector}).at("MWPM");
  ASSERT_TRUE(result.contains(logicalQubit));
  EXPECT_EQ(result.at(logicalQubit), std::vector<char>{'X'});
}

////////////////////////////////////////////////////////////
/// @brief Verifies MWPM weights conditional fault outcome branches.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMWeightsConditionalFaultOutcomeBranches) {
  const QubitCoordinates physicalQubit{0, 0};
  const QubitCoordinates logicalQubit{0};
  const Detector detector{{physicalQubit, {0}}};

  Encoding encoding("None");
  Noise noise("Depolarizing[GateLevel]", {0.001, 0.01, 2});
  InitializeDecoderNoiseSchedule(encoding, noise, {physicalQubit});

  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, "I", {physicalQubit}};
  faultEvent.outcomes.push_back({0.2, {detector}, {{logicalQubit, {'X'}}}, 0});
  faultEvent.outcomes.push_back({0.8, {detector}, {}, 1});

  const auto EmptyEvent = [&](const std::string& operationLabel) {
    FaultEvent event;
    event.faultOperationType = operationLabel;
    event.circuitLocation = faultEvent.circuitLocation;
    event.outcomes.push_back({1.0, {}, {}});
    return event;
  };

  Decoding decoding({"MWPM"});
  decoding.Initialize({faultEvent, EmptyEvent("Y"), EmptyEvent("Z")}, noise);
  const auto result = decoding.Decode({detector}).at("MWPM");
  EXPECT_FALSE(result.contains(logicalQubit));
}

////////////////////////////////////////////////////////////
/// @brief MWPM decodes one-detector outcomes through the boundary.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSingleDetectorOutcomeReturnsBoundaryLogicalFlip) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, "I", {QubitCoordinates{0, 0}}};
  faultEvent.outcomes.push_back({0.1, {detectorA}, {{QubitCoordinates{0}, {'X'}}}});

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"MWPM"});
  decoding.Initialize({faultEvent}, noise);

  const auto result = decoding.Decode({detectorA});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});
}

////////////////////////////////////////////////////////////
/// @brief Parallel edge construction propagates malformed-detector errors to the caller.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMPropagatesParallelTopologyErrors) {
  const Detector emptyDetector;
  const Detector validDetector{{QubitCoordinates{0, 0}, {0}}};
  FaultEvent event;
  event.faultOperationType = "X";
  event.circuitLocation = {0, "I", {QubitCoordinates{0, 0}}};
  event.outcomes.push_back({0.1, {emptyDetector, validDetector}, {}});
  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"MWPM"});
  try {
    decoding.Initialize({event}, noise);
    FAIL() << "Malformed detector must fail inside topology construction.";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("FirstDetectorComponent"), std::string::npos);
  }
}

////////////////////////////////////////////////////////////
/// @struct DecodingReadoutFixture
/// @brief Unencoded fixture that returns synthetic fault events without physical calibration.
////////////////////////////////////////////////////////////
struct DecodingReadoutFixture : None {
    ////////////////////////////////////////////////////////////
    /// @brief Constructs the unencoded context-selection fixture.
    ////////////////////////////////////////////////////////////
    DecodingReadoutFixture() : None("") {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Synthetic branches; no physical fault calibration is needed for this unit test.
    ////////////////////////////////////////////////////////////
    std::vector<FaultEvent> events;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the fixture's known branches without physical calibration.
    ///
    /// @param noise Unused configured noise.
    /// @param circuitIdentifier Unused selected circuit identifier.
    /// @param mode Unused calibration policy.
    /// @return Owned synthetic fault events.
    ////////////////////////////////////////////////////////////
    const std::vector<FaultEvent>& GetFaultOutcomes(
        const Noise& noise,
        const std::string& circuitIdentifier,
        DecoderFaultModelMode mode = DecoderFaultModelMode::ADAPTIVE) const override {
      (void)mode;
      (void)noise;
      (void)circuitIdentifier;
      return events;
    }
};

////////////////////////////////////////////////////////////
/// @brief Cache-coalesced memory aliases preserve all selected readouts and fidelity frames.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSelectsReadoutsBeforeCacheCoalescing) {
  const ScopedDecodingResourcesRoot resourcesRoot(testDir / "ReadoutSelection");
  RESET_CACHE = false;
  LOGGING = Logging::NONE;

  const PauliEigenstate initial{{{0}, {'X', true}}};
  const PauliOperator x{false, {{{0}, 'X'}}}, z{false, {{{0}, 'Z'}}};
  const std::string xId = "Memory(+X|X)", zId = "Memory(+X|Z)";
  const CircuitLayout body{{{"I", {{0}}}}};
  // Reuse the same cache roots as the configured observable set changes. A warm
  // topology must not retain the previous projection or omit the second alias.
  for (const bool fidelity : {false, true}) {
    Encoding encoding("None");
    Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.001, 1});
    const PauliOperator second = (fidelity ? PauliOperator{false, {}} : z);
    encoding().Initialize(
        {{xId, body}, {zId, body}}, {{initial, {{x, xId}, {second, zId}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    DecodingReadoutFixture code;
    static_cast<None&>(code) = dynamic_cast<const None&>(encoding());
    for (const char correction : {'X', 'Z'}) {
      const std::uint16_t offset = ((correction == 'X') ? 0 : 3);
      auto event =
          BuildSingleDetectorMwpmFaultEvent(Detector{{{offset, 0}, {0}}}, {0}, 0.5, {{{0}, {correction}}}, offset);
      event.outcomes[0].detectors.push_back(Detector{{{static_cast<std::uint16_t>(offset + 1), 0}, {0}}});
      event.outcomes[0].detectors.push_back(Detector{{{static_cast<std::uint16_t>(offset + 2), 0}, {0}}});
      code.events.push_back(std::move(event));
    }
    if (!fidelity) {
      EXPECT_EQ(ResolveFaultOutcomeCacheContexts(code, "Memory").size(), 1U);
    }
    for (const std::string& request :
         {std::string{},
          std::string("Memory"),
          std::string("Memory(AVG)"),
          std::string("Memory(WRST)"),
          std::string("FallbackCircuit")}) {
      SCOPED_TRACE(request + (fidelity ? " fidelity" : " Pauli"));
      EXPECT_EQ(ResolveFaultOutcomeCacheContexts(code, request, false).size(), 2U);
      MWPM decoder(code, noise, request);
      MWPM warm(code, noise, request);
      for (const auto& event : code.events) {
        const auto& outcome = event.outcomes.front();
        EXPECT_EQ(decoder.Decode(outcome.detectors), outcome.observables);
        EXPECT_EQ(warm.Decode(outcome.detectors), outcome.observables);
      }
    }
    // Exact selection must not accidentally include the other alias.
    EXPECT_EQ(ResolveFaultOutcomeCacheContexts(code, xId, false).size(), 1U);
    MWPM xOnly(code, noise, xId);
    EXPECT_TRUE(xOnly.Decode(code.events[0].outcomes[0].detectors).empty());
    EXPECT_EQ(xOnly.Decode(code.events[1].outcomes[0].detectors), code.events[1].outcomes[0].observables);
  }
}

////////////////////////////////////////////////////////////
/// @brief Joint readout removes only unobserved frame ambiguity, including after clone/refresh.
///
/// Two unrelated faults keep the ambiguous location's share of the total probability below one half.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMJointParityResolvesEquivalentBellLabels) {
  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.01, 2});
  InitializeDecoderNoiseSchedule(encoding, noise, {{0, 0}, {1, 0}, {2, 0}});
  const std::vector<Detector> detectors{{{{0, 0}, {0}}}, {{{1, 0}, {0}}}, {{{2, 0}, {0}}}};
  auto event = BuildSingleDetectorMwpmFaultEvent(detectors[0], {0, 0}, 0.5, {{{0}, {'X'}}});
  event.outcomes[0].detectors = detectors;
  event.outcomes.push_back(event.outcomes[0]);
  event.outcomes[1].branchId = 1;
  event.outcomes[1].observables = {{{1}, {'X'}}};
  const std::vector<FaultEvent> events{
      event,
      BuildSingleDetectorMwpmFaultEvent(Detector{{{3, 0}, {0}}}, {1, 0}, 1.0, {}),
      BuildSingleDetectorMwpmFaultEvent(Detector{{{4, 0}, {0}}}, {2, 0}, 1.0, {})};
  const PauliOperator zz{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
  MWPM joint(events, noise, {zz});
  DecoderDiagnostic diagnostic;
  const auto correction = joint.DecodeWithDiagnostics(detectors, diagnostic);
  EXPECT_TRUE(diagnostic.singleFaultLift);
  bool flip = false;
  for (const auto& [q, letters] : correction) {
    for (const char letter : letters) {
      flip ^= (letter != 'Z');
    }
  }
  EXPECT_TRUE(flip);
  EXPECT_EQ(joint.Decode(detectors), correction);
  EXPECT_EQ(joint.Clone()->Decode(detectors), correction);
  noise.localization().UpdateNoiseParameter(0.005, 0);
  joint.RefreshDecoderWeights(noise);
  EXPECT_EQ(joint.Decode(detectors), correction);
  EXPECT_EQ(event.outcomes[0].observables, (decltype(event.outcomes[0].observables){{{0}, {'X'}}}));
  EXPECT_EQ(event.outcomes[1].observables, (decltype(event.outcomes[1].observables){{{1}, {'X'}}}));

  // Measuring Z0 as well distinguishes the two explanations. Neither full-frame
  // decoding nor a genuinely conflicting parity context may invent a unique lift.
  MWPM full(events, noise);
  diagnostic = {};
  full.DecodeWithDiagnostics(detectors, diagnostic);
  EXPECT_FALSE(diagnostic.singleFaultLift);
  MWPM distinct(events, noise, {zz, {false, {{{0}, 'Z'}}}});
  diagnostic = {};
  distinct.DecodeWithDiagnostics(detectors, diagnostic);
  EXPECT_FALSE(diagnostic.singleFaultLift);
}

////////////////////////////////////////////////////////////
/// @brief Projection preserves a vector of dependent, signed, mixed-axis Pauli parities.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMJointParityPreservesAllRequestedObservables) {
  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.01, 2});
  InitializeDecoderNoiseSchedule(encoding, noise, {{0, 0}});
  const std::vector<PauliOperator> requested{
      {false, {{{0}, 'Z'}, {{1}, 'Z'}}},
      {true, {{{0}, 'X'}, {{1}, 'X'}}},
      {false, {{{0}, 'Y'}, {{1}, 'Y'}}},
      {true, {{{0}, 'Z'}, {{1}, 'Z'}}}};
  FaultEvent event;
  event.faultOperationType = "X";
  event.circuitLocation = {0, "I", {{0, 0}}};
  for (unsigned mask = 0; mask < 16; ++mask) {
    FaultOutcome outcome;
    outcome.branchId = mask;
    outcome.probability = 1.0 / 16;
    for (unsigned bit = 0; bit < 4; ++bit) {
      if (mask & (1U << bit)) {
        outcome.observables[{static_cast<std::uint16_t>(bit / 2)}].push_back(bit % 2 ? 'Z' : 'X');
      }
    }
    for (std::uint16_t i = 0; i < 3; ++i) {
      outcome.detectors.push_back(Detector{{{static_cast<std::uint16_t>(mask), i}, {0}}});
    }
    event.outcomes.push_back(std::move(outcome));
  }
  const auto Parity = [](const auto& corrections, const PauliOperator& observable) {
    bool flip = false;
    for (const auto& [q, letters] : corrections) {
      const auto axis = observable.second.find(q);
      if (axis == observable.second.end() || axis->second == 'I') {
        continue;
      }
      for (const auto letter : letters) {
        flip ^= (letter != 'I' && letter != axis->second);
      }
    }
    return flip;
  };
  MWPM joint({event}, noise, requested);
  for (const auto& outcome : event.outcomes) {
    const auto actual = joint.Decode(outcome.detectors);
    for (const auto& observable : requested) {
      EXPECT_EQ(Parity(actual, observable), Parity(outcome.observables, observable)) << outcome.branchId;
    }
  }
  EXPECT_THROW((MWPM({event}, noise, {{false, {{{0}, 'Q'}}}})), std::invalid_argument);
}

////////////////////////////////////////////////////////////
/// @brief Equal-weight logical alternatives give the same answer with and without diagnostics.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSameEndpointEqualWeightAgreesWithDiagnostics) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 0}, 1.0, {});
  const FaultEvent logicalParityEvent =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 1}, 1.0, {{QubitCoordinates{0}, {'X'}}});

  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.01, 2});
  InitializeDecoderNoiseSchedule(encoding, noise, {QubitCoordinates{0, 0}, QubitCoordinates{0, 1}});
  Decoding decoding({"MWPM"});
  decoding.Initialize({emptyParityEvent, logicalParityEvent}, noise);

  const auto result = decoding.Decode({detectorA});
  ASSERT_TRUE(result.contains("MWPM"));
  const auto& parity = result.at("MWPM");
  EXPECT_TRUE(
      parity.empty() ||
      (parity.size() == 1 && parity.contains(QubitCoordinates{0}) &&
       parity.at(QubitCoordinates{0}) == std::vector<char>{'X'}));
  std::map<std::string, DecoderDiagnostic> diagnostics;
  decoding.SetDiagnosticOutput(&diagnostics);
  EXPECT_EQ(decoding.Decode({detectorA}), result);
  const auto& diagnostic = diagnostics.at("MWPM");
  ASSERT_EQ(diagnostic.edges.size(), 2U);
  std::size_t selected = 0;
  for (const auto& edge : diagnostic.edges) {
    EXPECT_LT(edge.first, diagnostic.detectors.size());
    EXPECT_FALSE(edge.second.has_value());
    selected += edge.selected;
  }
  EXPECT_EQ(selected, 1U);
}

////////////////////////////////////////////////////////////
/// @brief MWPM chooses the lower-weight logical parity class for same endpoints.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSameEndpointLowerWeightLogicalParityWins) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 0}, 0.01, {});
  const FaultEvent logicalParityEvent =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 1}, 1.0, {{QubitCoordinates{0}, {'X'}}});

  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.01, 2});
  InitializeDecoderNoiseSchedule(encoding, noise, {QubitCoordinates{0, 0}, QubitCoordinates{0, 1}});
  Decoding decoding({"MWPM"});
  decoding.Initialize({emptyParityEvent, logicalParityEvent}, noise);

  const auto result = decoding.Decode({detectorA});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});
}

////////////////////////////////////////////////////////////
/// @brief Equivalent branches at one location sum their mutually exclusive probabilities.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMEquivalentExclusiveBranchesOutweighCompetingEdge) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 0}, 0.30, {});
  const FaultEvent logicalParityEventA =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 1}, 0.16, {{QubitCoordinates{0}, {'X'}}});
  const FaultEvent logicalParityEventB =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 1}, 0.16, {{QubitCoordinates{0}, {'X'}}}, 1);

  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.01, 2});
  InitializeDecoderNoiseSchedule(encoding, noise, {QubitCoordinates{0, 0}, QubitCoordinates{0, 1}});
  Decoding decoding({"MWPM"});
  decoding.Initialize({emptyParityEvent, logicalParityEventA, logicalParityEventB}, noise);

  const auto result = decoding.Decode({detectorA});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}))
      << "Diagnostic: duplicate logical-parity columns are not combining enough probability "
      << "to beat a single less-likely empty-parity edge.";
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});
}

////////////////////////////////////////////////////////////
/// @brief Independent equivalent parents jointly outweigh the competing empty-parity edge.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMEquivalentIndependentParentsOutweighCompetingEdge) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 0}, 0.38, {});
  const FaultEvent logicalParityEventA =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 1}, 0.31, {{QubitCoordinates{0}, {'X'}}});
  const FaultEvent logicalParityEventB =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 2}, 0.31, {{QubitCoordinates{0}, {'X'}}});

  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.01, 2});
  InitializeDecoderNoiseSchedule(
      encoding, noise, {QubitCoordinates{0, 0}, QubitCoordinates{0, 1}, QubitCoordinates{0, 2}});
  Decoding decoding({"MWPM"});
  decoding.Initialize({emptyParityEvent, logicalParityEventA, logicalParityEventB}, noise);

  const auto result = decoding.Decode({detectorA});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}))
      << "Equivalent edges from distinct physical parent events should combine, not use only "
      << "the single strongest parent probability.";
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});
}

////////////////////////////////////////////////////////////
/// @brief Independent equivalent mechanisms combine by odd parity.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMIndependentEquivalentEdgesUseOddParityProbability) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 0}, 0.46, {});
  const FaultEvent logicalParityEventA =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 1}, 0.27, {{QubitCoordinates{0}, {'X'}}});
  const FaultEvent logicalParityEventB =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 2}, 0.27, {{QubitCoordinates{0}, {'X'}}});

  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.01, 2});
  InitializeDecoderNoiseSchedule(
      encoding, noise, {QubitCoordinates{0, 0}, QubitCoordinates{0, 1}, QubitCoordinates{0, 2}});

  Decoding decoding({"MWPM"});
  decoding.Initialize({emptyParityEvent, logicalParityEventA, logicalParityEventB}, noise);

  const auto result = decoding.Decode({detectorA}).at("MWPM");
  EXPECT_TRUE(result.empty());
}

////////////////////////////////////////////////////////////
/// @brief MWPM same-endpoint equal-weight tie handling is input-order independent.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSameEndpointTieIsIndependentOfFaultEventOrder) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 0}, 1.0, {});
  const FaultEvent logicalParityEvent =
      BuildSingleDetectorMwpmFaultEvent(detectorA, QubitCoordinates{0, 1}, 1.0, {{QubitCoordinates{0}, {'X'}}});

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding emptyFirst({"MWPM"});
  emptyFirst.Initialize({emptyParityEvent, logicalParityEvent}, noise);
  Decoding logicalFirst({"MWPM"});
  logicalFirst.Initialize({logicalParityEvent, emptyParityEvent}, noise);

  const auto emptyFirstResult = emptyFirst.Decode({detectorA});
  const auto logicalFirstResult = logicalFirst.Decode({detectorA});
  ASSERT_TRUE(emptyFirstResult.contains("MWPM"));
  ASSERT_TRUE(logicalFirstResult.contains("MWPM"));
  EXPECT_EQ(emptyFirstResult.at("MWPM"), logicalFirstResult.at("MWPM"));
}

////////////////////////////////////////////////////////////
/// @brief MWPM decomposes even multi-detector outcomes into nearest pairs.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMPairsEvenMultiDetectorOutcome) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  Detector detectorB{{QubitCoordinates{1, 0}, {0}}};
  Detector detectorC{{QubitCoordinates{10, 0}, {0}}};
  Detector detectorD{{QubitCoordinates{11, 0}, {0}}};
  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, "I", {QubitCoordinates{0, 0}}};
  faultEvent.outcomes.push_back({0.1, {detectorA, detectorB, detectorC, detectorD}, {{QubitCoordinates{0}, {'Z'}}}});

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"MWPM"});
  decoding.Initialize({faultEvent}, noise);

  const auto result = decoding.Decode({detectorA, detectorB});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'Z'});
}

////////////////////////////////////////////////////////////
/// @brief MWPM pairs the leftover detector in odd multi-detector outcomes to boundary.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMPairsOddMultiDetectorOutcomeToBoundary) {
  Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
  Detector detectorB{{QubitCoordinates{1, 0}, {0}}};
  Detector detectorC{{QubitCoordinates{10, 0}, {0}}};
  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, "I", {QubitCoordinates{0, 0}}};
  faultEvent.outcomes.push_back({0.1, {detectorA, detectorB, detectorC}, {{QubitCoordinates{0}, {'X', 'Z'}}}});

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"MWPM"});
  decoding.Initialize({faultEvent}, noise);

  const auto result = decoding.Decode({detectorC});
  ASSERT_TRUE(result.contains("MWPM"));
  ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
  EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), (std::vector<char>{'X', 'Z'}));
}

////////////////////////////////////////////////////////////
/// @brief MWPM decodes a known subset from a large fault-event set.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMLargeKnownAnswerFaultEventSet) {
  const std::uint64_t pairCount = 1500;
  const std::uint64_t selectedPairCount = 100;
  std::vector<FaultEvent> faultEvents = BuildKnownAnswerFaultEvents(pairCount);
  std::vector<Detector> defects;
  defects.reserve(2 * selectedPairCount);
  for (std::uint64_t pairIndex = 0; pairIndex < selectedPairCount; ++pairIndex) {
    defects.push_back(faultEvents[pairIndex].outcomes.front().detectors[0]);
    defects.push_back(faultEvents[pairIndex].outcomes.front().detectors[1]);
  }

  Noise noise("Depolarizing", {0.001, 0.01, 2});
  Decoding decoding({"MWPM"});
  decoding.Initialize(faultEvents, noise);

  const auto result = decoding.Decode(defects);
  ASSERT_TRUE(result.contains("MWPM"));
  EXPECT_EQ(result.at("MWPM").size(), selectedPairCount);
  for (std::uint64_t pairIndex = 0; pairIndex < selectedPairCount; ++pairIndex) {
    const QubitCoordinates logicalQubit{static_cast<std::uint16_t>(pairIndex)};
    ASSERT_TRUE(result.at("MWPM").contains(logicalQubit));
    EXPECT_EQ(result.at("MWPM").at(logicalQubit), std::vector<char>{'Z'});
  }
}

////////////////////////////////////////////////////////////
/// @brief Builds a detector for the synthetic correlated-matching fixtures.
///
/// @param index Coordinate distinguishing the detector.
/// @param family Detector family containing its matching edges.
/// @return Detector at measurement cycle zero.
////////////////////////////////////////////////////////////
static Detector BuildFamilyDetector(const std::uint16_t index, const DetectorFamily family) {
  Detector detector{{QubitCoordinates{index}, {0}}};
  detector.family = family;
  return detector;
}

////////////////////////////////////////////////////////////
/// @brief Builds one single-outcome X fault at its own location for the synthetic fixtures.
///
/// @param location Coordinate identifying the fault location.
/// @param probability Conditional probability of the outcome.
/// @param detectors Detectors fired by the fault.
/// @param observables Logical flips caused by the fault.
/// @return Fault event with one outcome.
////////////////////////////////////////////////////////////
static FaultEvent BuildFamilyFaultEvent(
    const std::uint16_t location,
    const double probability,
    const std::vector<Detector>& detectors,
    const QubitPauliCorrections& observables = {}) {
  FaultEvent event;
  event.faultOperationType = "X";
  event.circuitLocation = {0, "I", {{location}}};
  event.outcomes = {{probability, detectors, observables, 0}};
  return event;
}

////////////////////////////////////////////////////////////
/// @brief Initializes one identity cycle on @p locations qubits and its localized noise schedule for the synthetic
/// fixtures.
///
/// @param encoding Encoding wrapper used by the fixture.
/// @param noise Noise object used by the fixture.
/// @param locations Number of fault locations.
////////////////////////////////////////////////////////////
static void InitializeFamilyFixture(Encoding& encoding, Noise& noise, const std::uint16_t locations) {
  std::vector<QubitCoordinates> qubits;
  for (std::uint16_t location = 0; location < locations; ++location) {
    qubits.push_back({location});
  }
  const PauliEigenstate init{{{0}, {'Z', true}}};
  encoding().Initialize(
      {{"cycle", {{{"I", qubits}}}}},
      {{init, {{{false, {{{0}, 'Z'}}}, "cycle"}}}},
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
}

////////////////////////////////////////////////////////////
/// @brief Correlated rewrites keep the sign of an edge above probability one half.
///
/// The rare joint fault gives P(x edge | z edge) = 0.2, below both 1/2 and P(x edge) = 0.75. The likely
/// joint fault gives P(x edge | z edge) = 0.92, above P(x edge) = 0.75.
////////////////////////////////////////////////////////////
TEST(MWPMMatching, CorrelatedRewriteKeepsNegativeEdgeSign) {
  RESOURCES_PATH /= "CorrelatedRewriteKeepsNegativeEdgeSign";
  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.8, 0.8, 1}, "ChannelInfidelity(WRST)");
  InitializeFamilyFixture(encoding, noise, 2);
  const Detector z = BuildFamilyDetector(0, DetectorFamily::Z_CHECK);
  const Detector x = BuildFamilyDetector(1, DetectorFamily::X_CHECK);
  const QubitPauliCorrections flip = {{{0}, {'X'}}};

  MWPM belowOneHalf({BuildFamilyFaultEvent(0, 0.1, {z, x}, flip), BuildFamilyFaultEvent(1, 1.0, {x})}, noise);
  EXPECT_NO_THROW(belowOneHalf.Decode({z}));
  EXPECT_EQ(belowOneHalf.Decode({z}), flip);
  EXPECT_TRUE(belowOneHalf.Decode({}).empty());

  MWPM aboveMarginal({BuildFamilyFaultEvent(0, 1.0, {z, x}, flip), BuildFamilyFaultEvent(1, 0.1, {x})}, noise);
  EXPECT_NO_THROW(aboveMarginal.Decode({z, x}));
  EXPECT_EQ(aboveMarginal.Decode({z, x}), flip);
  EXPECT_EQ(aboveMarginal.Clone()->Decode({z, x}), flip);
}

////////////////////////////////////////////////////////////
/// @brief Correlated matching cannot override the correction of up to (d-1)/2 faults.
///
/// A common fault pairs a Z-check edge with every X-check edge except the rare ones, so selecting
/// that Z-check edge makes the longer logical path cheaper than the correct rare edges. At distance 3
/// (boundary -(flip)- x0 - x1 - boundary) one fault stays correctable; at distance 5
/// (boundary -(flip)- x0 - x1 - x2 - x3 - boundary) two faults do.
////////////////////////////////////////////////////////////
TEST(MWPMMatching, EdgeCountCheckKeepsCorrectableFaults) {
  RESOURCES_PATH /= "EdgeCountCheckKeepsCorrectableFaults";
  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {1e-6, 1e-6, 1}, "ChannelInfidelity(WRST)");
  InitializeFamilyFixture(encoding, noise, 5);
  const auto XDetector = [](const std::uint16_t index) { return BuildFamilyDetector(index, DetectorFamily::X_CHECK); };
  const Detector first = BuildFamilyDetector(10, DetectorFamily::Z_CHECK);
  const Detector second = BuildFamilyDetector(11, DetectorFamily::Z_CHECK);
  const QubitPauliCorrections flip = {{{0}, {'Z'}}};

  const auto ExpectCorrect = [&](const std::vector<FaultEvent>& events, const std::size_t faults) {
    MWPM decoder(events, noise);
    for (std::size_t i = 0; i < events.size(); ++i) {
      const auto& a = events[i].outcomes.front();
      EXPECT_EQ(decoder.Decode(a.detectors), a.observables) << "fault " << i;
      EXPECT_EQ(decoder.Clone()->Decode(a.detectors), a.observables) << "clone fault " << i;
      DecoderDiagnostic diagnostic;
      EXPECT_EQ(decoder.DecodeWithDiagnostics(a.detectors, diagnostic), a.observables) << "diagnostic fault " << i;
      for (std::size_t j = i + 1; faults == 2 && j < events.size(); ++j) {
        const auto& b = events[j].outcomes.front();
        auto detectors = a.detectors;
        detectors.insert(detectors.end(), b.detectors.begin(), b.detectors.end());
        const QubitPauliCorrections expected =
            ((a.observables.empty() != b.observables.empty()) ? flip : QubitPauliCorrections{});
        EXPECT_EQ(decoder.Decode(detectors), expected) << "faults " << i << " and " << j;
      }
    }
  };

  ExpectCorrect(
      {BuildFamilyFaultEvent(0, 1.0, {first, XDetector(0)}, flip),
       BuildFamilyFaultEvent(1, 1.0, {first, XDetector(0), XDetector(1)}),
       BuildFamilyFaultEvent(2, 0.02, {first, XDetector(1)}),
       BuildFamilyFaultEvent(3, 1.0, {}),
       BuildFamilyFaultEvent(4, 1.0, {})},
      1);

  ExpectCorrect(
      {BuildFamilyFaultEvent(0, 1.0, {first, XDetector(0)}, flip),
       BuildFamilyFaultEvent(1, 1.0, {first, XDetector(0), XDetector(1)}),
       BuildFamilyFaultEvent(2, 1.0, {second, XDetector(1), XDetector(2)}),
       BuildFamilyFaultEvent(3, 0.02, {first, XDetector(2), XDetector(3)}),
       BuildFamilyFaultEvent(4, 0.02, {second, XDetector(3)})},
      2);
}

////////////////////////////////////////////////////////////
/// @brief A synthetic boundary edge keeps probability 1e-12 even when it carries an active fault label.
////////////////////////////////////////////////////////////
TEST(MWPMMatching, SyntheticBoundaryKeepsFixedProbability) {
  RESOURCES_PATH /= "SyntheticBoundaryKeepsFixedProbability";
  Encoding encoding("None");
  Noise noise("Depolarizing(X:1|Y:0|Z:0)[GateLevel]", {0.001, 0.1, 2}, "ChannelInfidelity(WRST)");
  InitializeFamilyFixture(encoding, noise, 2);
  const Detector a = BuildFamilyDetector(0, DetectorFamily::Z_CHECK);
  const Detector b = BuildFamilyDetector(1, DetectorFamily::Z_CHECK);
  FaultEvent boundary = BuildFamilyFaultEvent(0, SYNTHETIC_BOUNDARY_PROBABILITY, {a});
  boundary.synthetic = true;
  MWPM decoder(
      {BuildFamilyFaultEvent(0, 1.0, {a, b}, {{{0}, {'Z'}}}), BuildFamilyFaultEvent(1, 1.0, {b}), boundary}, noise);
  const double expected = std::log((1.0 - SYNTHETIC_BOUNDARY_PROBABILITY) / SYNTHETIC_BOUNDARY_PROBABILITY);
  for (const double strength : {0.001, 0.1}) {
    SCOPED_TRACE(strength);
    noise.localization().UpdateNoiseParameter(strength, 0);
    decoder.RefreshDecoderWeights(noise);
    DecoderDiagnostic diagnostic;
    decoder.DecodeWithDiagnostics({}, diagnostic);
    std::size_t syntheticEdges = 0;
    for (const auto& edge : diagnostic.edges) {
      if (edge.syntheticBoundary) {
        ++syntheticEdges;
        EXPECT_NEAR(edge.weight, expected, MWPM_EDGE_WEIGHT_TOLERANCE);
      }
    }
    EXPECT_EQ(syntheticEdges, 1);
  }
}

////////////////////////////////////////////////////////////
/// @brief Surface-code synthetic boundary edges keep one weight in every MWPM mode and at every strength.
////////////////////////////////////////////////////////////
TEST_F(DecodingTest, MWPMSyntheticBoundaryWeightIsFixedInEveryMode) {
  const ScopedDecodingResourcesRoot resourcesRoot(GetTestScratchPath() / "FaultSimDecodingSyntheticBoundaryTest");
  LOGGING = Logging::NONE;

  const std::string circuitId = "MWPMSyntheticBoundaryWeight";
  std::unordered_map<std::string, CircuitLayout> circuitLayouts;
  circuitLayouts[circuitId] = {{{"I", {QubitCoordinates{0, 0}}}}};
  const PauliEigenstate initialization{{QubitCoordinates{0, 0}, {'Z', true}}};
  const PauliOperator observable{false, {{QubitCoordinates{0, 0}, 'Z'}}};
  CircuitConfigurationMap initializationObservableConfigs;
  initializationObservableConfigs[initialization].push_back({observable, circuitId});
  const double expected = std::log((1.0 - SYNTHETIC_BOUNDARY_PROBABILITY) / SYNTHETIC_BOUNDARY_PROBABILITY);

  for (const std::string mode : {"MWPM", "MWPM(UniformGeneral)", "MWPM(UniformPauli)"}) {
    SCOPED_TRACE(mode);
    Encoding encoding("RotatedSurfaceCode(3)");
    Noise noise("Depolarizing[GateLevel]", {1e-6, 0.1, 2}, "ChannelInfidelity(AVG)");
    encoding().Initialize(circuitLayouts, initializationObservableConfigs, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    Decoding decoding({mode});
    for (const double strength : {1e-6, 0.1}) {
      SCOPED_TRACE(strength);
      noise.localization().UpdateNoiseParameter(strength, 0);
      noise.localization().ConstructNoiseMap(encoding, noise);
      decoding.RefreshDecoderWeights(encoding, noise, circuitId);
      std::map<std::string, DecoderDiagnostic> diagnostics;
      decoding.SetDiagnosticOutput(&diagnostics);
      decoding.Decode({});
      decoding.SetDiagnosticOutput(nullptr);
      std::size_t syntheticEdges = 0;
      for (const auto& edge : diagnostics.at(Decoding::ConstructDecoderIdentifier(mode)).edges) {
        if (edge.syntheticBoundary) {
          ++syntheticEdges;
          EXPECT_NEAR(edge.weight, expected, MWPM_EDGE_WEIGHT_TOLERANCE);
        }
      }
      EXPECT_GT(syntheticEdges, 0);
    }
  }
}
