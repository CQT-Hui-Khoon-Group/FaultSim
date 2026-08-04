////////////////////////////////////////////////////////////
/// @file test_decoding.cpp
/// @brief Tests for decoding configuration, construction, and integration with encoding and noise
///
/// Uses temporary decoder and noise configuration files to validate parsing, defaults,
/// and error reporting for syndrome-based decoding paths used in FaultSim experiments.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <gtest/gtest.h>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Logging/Logging.hpp>
#include <Simulation/Utility/Utility.hpp>
#include <Simulation/Utility/Paths.hpp>
#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Visualization/Visualization.hpp>
#include <test_paths.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_map>

////////////////////////////////////////////////////////////
/// @brief Builds a detector at one 3D lattice coordinate and one measurement cycle.
///
/// @param x X coordinate.
/// @param y Y coordinate.
/// @param z Z coordinate.
/// @param cycle Measurement cycle index.
/// @return Detector keyed by the lattice coordinate.
////////////////////////////////////////////////////////////
Detector MakeLatticeDetector(
    std::uint16_t x,
    std::uint16_t y,
    std::uint16_t z,
    std::uint64_t cycle = 0) {
  return Detector{{QubitCoordinates{x, y, z}, {cycle}}};
}

////////////////////////////////////////////////////////////
/// @brief Flattens one 3D lattice coordinate into a node index.
///
/// @param x X coordinate.
/// @param y Y coordinate.
/// @param z Z coordinate.
/// @param latticeSize Number of sites per dimension.
/// @return Flat node index.
////////////////////////////////////////////////////////////
std::uint64_t LatticeNodeIndex(
    std::uint64_t x,
    std::uint64_t y,
    std::uint64_t z,
    std::uint64_t latticeSize) {
  return (z * latticeSize * latticeSize) + (y * latticeSize) + x;
}

////////////////////////////////////////////////////////////
/// @brief Creates a graphlike 3D nearest-neighbor lattice of fault events.
///
/// Interior nearest-neighbor links become two-detector fault outcomes. Surface
/// detectors also receive a one-detector boundary outcome.
///
/// @param latticeSize Number of sites per dimension.
/// @return Fault events describing the lattice.
////////////////////////////////////////////////////////////
std::vector<FaultEvent> BuildLatticeFaultEvents(
    std::uint64_t latticeSize) {
  std::vector<FaultEvent> faultEvents;
  const std::uint64_t nodeCount = latticeSize * latticeSize * latticeSize;
  faultEvents.reserve(3 * nodeCount + 6 * latticeSize * latticeSize);

  auto MakeEvent = [](
      const std::string& label,
      const Detector& firstDetector,
      const std::vector<Detector>& detectors) {
    FaultEvent faultEvent;
    faultEvent.faultOperationType = "X";
    faultEvent.circuitLocation = {0, label, {firstDetector.begin()->first}};
    faultEvent.outcomes.push_back({0.1, detectors, {}});
    return faultEvent;
  };

  for (std::uint64_t x = 0; x < latticeSize; ++x) {
    for (std::uint64_t y = 0; y < latticeSize; ++y) {
      for (std::uint64_t z = 0; z < latticeSize; ++z) {
        const Detector detector = MakeLatticeDetector(x, y, z);
        if (x + 1 < latticeSize) {
          const Detector neighbor = MakeLatticeDetector(x + 1, y, z);
          faultEvents.push_back(MakeEvent("LatticeX", detector, {detector, neighbor}));
        }
        if (y + 1 < latticeSize) {
          const Detector neighbor = MakeLatticeDetector(x, y + 1, z);
          faultEvents.push_back(MakeEvent("LatticeY", detector, {detector, neighbor}));
        }
        if (z + 1 < latticeSize) {
          const Detector neighbor = MakeLatticeDetector(x, y, z + 1);
          faultEvents.push_back(MakeEvent("LatticeZ", detector, {detector, neighbor}));
        }
        if (x == 0 || y == 0 || z == 0 ||
            x + 1 == latticeSize || y + 1 == latticeSize || z + 1 == latticeSize) {
          faultEvents.push_back(MakeEvent("Boundary", detector, {detector}));
        }
      }
    }
  }
  return faultEvents;
}

////////////////////////////////////////////////////////////
/// @brief Creates disjoint two-detector events with known logical flips.
///
/// @param pairCount Number of disjoint detector pairs to create.
/// @return Fault events whose selected defects have a predictable observable answer.
////////////////////////////////////////////////////////////
std::vector<FaultEvent> BuildKnownAnswerFaultEvents(
    std::uint64_t pairCount) {
  std::vector<FaultEvent> faultEvents;
  faultEvents.reserve(pairCount);
  for (std::uint64_t pairIndex = 0; pairIndex < pairCount; ++pairIndex) {
    const Detector firstDetector = MakeLatticeDetector(
        static_cast<std::uint16_t>(2 * pairIndex),
        0,
        0);
    const Detector secondDetector = MakeLatticeDetector(
        static_cast<std::uint16_t>((2 * pairIndex) + 1),
        0,
        0);
    FaultEvent faultEvent;
    faultEvent.faultOperationType = "X";
    faultEvent.circuitLocation = {0, "KnownPair", {firstDetector.begin()->first}};
    faultEvent.outcomes.push_back({
        0.1,
        {firstDetector, secondDetector},
        {{QubitCoordinates{static_cast<std::uint16_t>(pairIndex)}, {'Z'}}}});
    faultEvents.push_back(faultEvent);
  }
  return faultEvents;
}

FaultEvent BuildSingleDetectorMwpmFaultEvent(
    const Detector& detector,
    const QubitCoordinates& locationQubit,
    const double outcomeProbability,
    const std::unordered_map<QubitCoordinates, std::vector<char>>& observables) {
  FaultEvent faultEvent;
  faultEvent.faultOperationType = "X";
  faultEvent.circuitLocation = {0, "I", {locationQubit}};
  faultEvent.outcomes.push_back({outcomeProbability, {detector}, observables});
  return faultEvent;
}

void InitializeDecoderNoiseSchedule(
    Encoding& encoding,
    Noise& noise,
    const std::vector<QubitCoordinates>& qubits) {
  const std::string circuitIdentifier = "MWPMProbabilitySchedule";
  CircuitLayout circuitLayout(1);
  circuitLayout.front()["I"] = qubits;

  const QubitCoordinates& observableQubit = qubits.front();
  const PauliEigenstate initialization{
      {observableQubit, {'Z', true}}};
  const PauliOperator observable{
      false,
      {{observableQubit, 'Z'}}};
  const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
      {circuitIdentifier, circuitLayout}};
  const std::unordered_map<
      PauliEigenstate,
      std::vector<std::pair<PauliOperator, std::string>>>
      initializationObservableConfigs = {
      {initialization, {{observable, circuitIdentifier}}}};

  encoding().Initialize(
      circuitLayouts,
      initializationObservableConfigs,
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
}

///////////////////////////////////////////
/// @brief Test fixture for decoding tests
///
/// Builds disposable decoder/encoding/noise configuration files under a temp directory.
///////////////////////////////////////////
class DecodingTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create temporary test directory
        testDir = std::filesystem::temp_directory_path() / "FaultSimDecodingTest";
        std::filesystem::create_directories(testDir);
        
        // Create test configuration files
        CreateTestConfigs();
    }
    
    void TearDown() override {
        // Clean up test directory
        std::filesystem::remove_all(testDir);
    }
    
    void CreateTestConfigs() {
        // Create test noise config
        std::filesystem::path noiseConfigPath = testDir / "test_noise_config.txt";
        std::ofstream noiseFile(noiseConfigPath);
        noiseFile << "Depolarizing(X:1|Y:1|Z:1)\n";
        noiseFile.close();
        
        // Create test encoding config
        std::filesystem::path encodingConfigPath = testDir / "test_encoding_config.txt";
        std::ofstream encodingFile(encodingConfigPath);
        encodingFile << "RotatedSurfaceCode(qubits=5,depth=10)\n";
        encodingFile.close();
    }
    
    std::filesystem::path testDir;
};

class ScopedDecodingResourcesRoot {
public:
    explicit ScopedDecodingResourcesRoot(const std::filesystem::path& resourcesPath)
        : priorResourcesPath(RESOURCES_PATH),
          priorResetCache(RESET_CACHE),
          priorLogging(LOGGING),
          resourcesPath(resourcesPath) {
        RESOURCES_PATH = resourcesPath;
        std::filesystem::remove_all(RESOURCES_PATH);
        std::filesystem::create_directories(RESOURCES_PATH);
    }

    ~ScopedDecodingResourcesRoot() {
        RESET_CACHE = priorResetCache;
        LOGGING = priorLogging;
        RESOURCES_PATH = priorResourcesPath;
        std::filesystem::remove_all(resourcesPath);
    }

    ScopedDecodingResourcesRoot(const ScopedDecodingResourcesRoot&) = delete;
    ScopedDecodingResourcesRoot& operator=(const ScopedDecodingResourcesRoot&) = delete;

private:
    std::filesystem::path priorResourcesPath;
    bool priorResetCache = false;
    Logging priorLogging = Logging::INFO;
    std::filesystem::path resourcesPath;
};

bool FindFirstCacheFile(
    const std::filesystem::path& root,
    const std::string& filename,
    std::filesystem::path& result) {
    if (!std::filesystem::exists(root)) {
        return false;
    }
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
        if (entry.is_regular_file() && entry.path().filename() == filename) {
            result = entry.path();
            return true;
        }
    }
    return false;
}

///////////////////////////////////////////
/// @brief Decoder name parsing and noise-range validation
///
/// Verifies that public decoder identifiers parse cleanly and that configured
/// noise ranges satisfy the numeric bounds expected by decoder setup.
///////////////////////////////////////////
TEST_F(DecodingTest, DecodingClassFunctionality) {
    // Test that we can create supported decoding parameters
    std::vector<std::string> decoderNames = {"MWPM", "Native"};
    std::tuple<double, double, std::size_t> noiseRange = {0.001, 0.1, 10};
    
    // Test that decoder names are valid for actual use
    EXPECT_FALSE(decoderNames.empty());
    EXPECT_EQ(decoderNames.size(), 2);
    
    // Test that we can parse decoder names
    for (const auto& decoder : decoderNames) {
        auto [type, args] = ParseParameterizedIdentifier(decoder);
        EXPECT_EQ(type, decoder);
        EXPECT_TRUE(args.empty());
    }
    
    // Test noise range validation
    auto [min, max, resolution] = noiseRange;
    EXPECT_GE(min, 0.0);
    EXPECT_LE(max, 1.0);
    EXPECT_GT(resolution, 0);
    EXPECT_LE(min, max);
}

///////////////////////////////////////////
/// @brief Decoder name parsing and validation
///
/// Verifies decoder name parsing and validation using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(DecodingTest, DecoderNameParsingFunctionality) {
    // Test that we can parse supported decoder names
    std::vector<std::string> validDecoderNames = {
        "MWPM",
        "Native"
    };
    
    for (const auto& name : validDecoderNames) {
        auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(name);
        EXPECT_EQ(decoderType, name);
        EXPECT_TRUE(decoderArgs.empty());
    }
    
    // Test decoder names with potential parameters
    std::vector<std::string> decoderNamesWithParams = {
        "CustomDecoder(threshold=0.1)",
        "HybridDecoder(alpha=0.5,beta=0.3)",
        "AdaptiveDecoder(max_iterations=1000)"
    };
    
    for (const auto& name : decoderNamesWithParams) {
        auto [decoderType, decoderArgs] = ParseParameterizedIdentifier(name);
        EXPECT_FALSE(decoderType.empty());
        EXPECT_FALSE(decoderArgs.empty());
    }
}

///////////////////////////////////////////
/// @brief Noise range validation
///
/// Verifies noise range functionality using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(DecodingTest, NoiseRangeFunctionality) {
    // Test that noise ranges work with actual Noise class
    std::vector<std::tuple<double, double, std::size_t>> testRanges = {
        {0.001, 0.01, 5},
        {0.01, 0.1, 10},
        {0.1, 1.0, 20}
    };
    
    for (const auto& range : testRanges) {
        auto [min, max, resolution] = range;
        EXPECT_GE(min, 0.0);
        EXPECT_LE(max, 1.0);
        EXPECT_GT(resolution, 0);
        EXPECT_LE(min, max);
        
        // Test that we can create a Noise object with this range
        EXPECT_NO_THROW({
            Noise noise("Depolarizing", range);
            std::string identifier = noise.GetNoiseIdentifier();
            EXPECT_FALSE(identifier.empty());
        });
    }
}

///////////////////////////////////////////
/// @brief Decoder combination validation
///
/// Verifies decoder combinations using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(DecodingTest, DecoderCombinationFunctionality) {
    // Test various decoder combinations
    std::vector<std::vector<std::string>> decoderCombinations = {
        {"MWPM"},
        {"Native"},
        {"MWPM", "Native"}
    };
    
    for (const auto& combination : decoderCombinations) {
        EXPECT_FALSE(combination.empty());
        
        // Test that each decoder in the combination is valid
        for (const auto& decoder : combination) {
            EXPECT_FALSE(decoder.empty());
            
            // Test that we can parse each decoder name
            auto [type, args] = ParseParameterizedIdentifier(decoder);
            EXPECT_EQ(type, decoder);
            EXPECT_TRUE(args.empty());
        }
    }
}

///////////////////////////////////////////
/// @brief Noise parameter generation
///
/// Verifies noise parameter generation using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(DecodingTest, NoiseParameterGenerationFunctionality) {
    // Test various noise ranges and resolutions
    std::vector<std::tuple<double, double, std::size_t>> testRanges = {
        {0.001, 0.01, 5},
        {0.01, 0.1, 10},
        {0.1, 1.0, 20}
    };
    
    for (const auto& range : testRanges) {
        auto [min, max, resolution] = range;
        
        // Test that we can generate noise parameters
        std::vector<double> noiseParams;
        double stepSize = (max - min) / (resolution - 1);
        
        for (std::size_t i = 0; i < resolution; ++i) {
            double param = min + i * stepSize;
            noiseParams.push_back(param);
        }
        
        EXPECT_EQ(noiseParams.size(), resolution);
        EXPECT_DOUBLE_EQ(noiseParams.front(), min);
        EXPECT_DOUBLE_EQ(noiseParams.back(), max);
        
        // Test that parameters are monotonically increasing
        for (std::size_t i = 1; i < noiseParams.size(); ++i) {
            EXPECT_GE(noiseParams[i], noiseParams[i-1]);
        }
    }
}

///////////////////////////////////////////
/// @brief Decoder name uniqueness
///
/// Verifies decoder name uniqueness using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(DecodingTest, DecoderNameUniquenessFunctionality) {
    // Test that different decoder names are unique
    std::vector<std::string> decoderNames = {"MWPM", "Native"};
    
    for (std::size_t i = 0; i < decoderNames.size(); ++i) {
        for (std::size_t j = i + 1; j < decoderNames.size(); ++j) {
            EXPECT_NE(decoderNames[i], decoderNames[j]);
        }
    }
    
    // Test case sensitivity
    std::vector<std::string> caseSensitiveNames = {"MWPM", "mwpm", "Mwpm", "mWpM"};
    for (std::size_t i = 0; i < caseSensitiveNames.size(); ++i) {
        for (std::size_t j = i + 1; j < caseSensitiveNames.size(); ++j) {
            EXPECT_NE(caseSensitiveNames[i], caseSensitiveNames[j]);
        }
    }
}

///////////////////////////////////////////
/// @brief Noise range mathematical properties
///
/// Verifies noise range mathematical properties using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(DecodingTest, NoiseRangeMathematicalProperties) {
    // Test that noise ranges are mathematically valid
    std::vector<std::tuple<double, double, std::size_t>> testRanges = {
        {0.001, 0.1, 10},
        {0.01, 0.5, 20},
        {0.1, 0.9, 50}
    };
    
    for (const auto& range : testRanges) {
        auto [min, max, resolution] = range;
        
        // Test mathematical properties
        EXPECT_GE(min, 0.0);
        EXPECT_LE(max, 1.0);
        EXPECT_GT(resolution, 0);
        EXPECT_LE(min, max);
        
        // Test that resolution makes sense for the range
        double rangeSize = max - min;
        EXPECT_GE(rangeSize, 0.0);
        
        // Test that we can generate noise values within the range
        double stepSize = rangeSize / (resolution - 1);
        EXPECT_GE(stepSize, 0.0);
    }
}

///////////////////////////////////////////
/// @brief Decoder name validation patterns
///
/// Verifies decoder name validation patterns using explicit assertions in this test.
///////////////////////////////////////////
TEST_F(DecodingTest, DecoderNameValidationPatterns) {
    // Test valid naming patterns
    std::vector<std::string> validPatterns = {
        "MWPM",
        "Native",
        "CustomDecoder",
        "HybridDecoder"
    };
    
    for (const auto& pattern : validPatterns) {
        EXPECT_FALSE(pattern.empty());
        
        // Check for common naming conventions
        bool hasValidFormat = (pattern == "MWPM" ||
                              pattern == "Native" ||
                              pattern.find("Decoder") != std::string::npos);
        EXPECT_TRUE(hasValidFormat);
        
        // Test that we can parse each pattern
        auto [type, args] = ParseParameterizedIdentifier(pattern);
        EXPECT_EQ(type, pattern);
        EXPECT_TRUE(args.empty());
    }
}

///////////////////////////////////////////
/// @brief Decoder identifier normalization maps None/Native aliases to NATIVE.
///////////////////////////////////////////
TEST_F(DecodingTest, DecoderIdentifierNormalizationMapsNoneAndNative) {
    EXPECT_EQ(Decoding::ConstructDecoderIdentifier("None"), NATIVE_DECODER_IDENTIFIER);
    EXPECT_EQ(Decoding::ConstructDecoderIdentifier("none"), NATIVE_DECODER_IDENTIFIER);
    EXPECT_EQ(Decoding::ConstructDecoderIdentifier("Native"), NATIVE_DECODER_IDENTIFIER);
    EXPECT_EQ(Decoding::ConstructDecoderIdentifier("NATIVE"), NATIVE_DECODER_IDENTIFIER);
    EXPECT_EQ(Decoding::ConstructDecoderIdentifier("MWPM"), "MWPM");
    EXPECT_EQ(Decoding::ConstructDecoderIdentifier("MWPM/Debug", true), "MWPM_Debug");
}

///////////////////////////////////////////
/// @brief Including native decoder should not duplicate an existing NATIVE identifier.
///////////////////////////////////////////
TEST_F(DecodingTest, GetDecoderIdentifiersIncludeNativeDoesNotDuplicateNative) {
    Decoding decodingWithNone({"None"});
    const auto idsFromNone = decodingWithNone.GetDecoderIdentifiers(true);
    EXPECT_EQ(idsFromNone.size(), 1u);
    EXPECT_EQ(idsFromNone.front(), NATIVE_DECODER_IDENTIFIER);

    Decoding decodingWithNative({"NATIVE"});
    const auto idsFromNative = decodingWithNative.GetDecoderIdentifiers(true);
    EXPECT_EQ(idsFromNative.size(), 1u);
    EXPECT_EQ(idsFromNative.front(), NATIVE_DECODER_IDENTIFIER);
}

///////////////////////////////////////////
/// @brief Native decoding initializes without constructing algorithmic decoders.
///////////////////////////////////////////
TEST_F(DecodingTest, NativeDecoderIdentifierDoesNotRequireAlgorithmicInitialization) {
    Noise noise("Depolarizing", {0.001, 0.01, 2});
    Decoding decoding({"None"});

    EXPECT_NO_THROW(decoding.Initialize({}, noise));
    EXPECT_TRUE(decoding.Decode({}).empty());
}

///////////////////////////////////////////
/// @brief Native-only encodings skip native initialization and reject algorithmic decoders.
///////////////////////////////////////////
TEST_F(DecodingTest, NativeOnlyEncodingChecksDecoderSupport) {
    Encoding encoding("None");
    Noise noise("Depolarizing", {0.001, 0.01, 2});
    Decoding nativeDecoding({"Native"});
    Decoding algorithmicDecoding({"MWPM"});

    EXPECT_FALSE(encoding().CheckDecoderSupport(nativeDecoding.GetDecoderIdentifiers()));
    EXPECT_TRUE(encoding().GetFaultOutcomes(noise, "").empty());
    EXPECT_THROW(
        encoding().CheckDecoderSupport(algorithmicDecoding.GetDecoderIdentifiers()),
        std::invalid_argument);
}

///////////////////////////////////////////
/// @brief MWPM warm topology cache avoids reloading fault outcomes.
///////////////////////////////////////////
TEST_F(DecodingTest, MWPMEncodingContextWarmInitDoesNotReloadFaultOutcomes) {
    const ScopedDecodingResourcesRoot resourcesRoot(
        std::filesystem::temp_directory_path() / "FaultSimDecodingWarmCacheTest");
    LOGGING = Logging::NONE;

    const std::string circuitId = "MWPMContextWarmCache";
    std::unordered_map<std::string, CircuitLayout> circuitLayouts;
    circuitLayouts[circuitId] = {{{"I", {QubitCoordinates{0, 0}}}}};

    const PauliEigenstate initialization{{QubitCoordinates{0, 0}, {'Z', true}}};
    const PauliOperator observable{false, {{QubitCoordinates{0, 0}, 'Z'}}};
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        initializationObservableConfigs;
    initializationObservableConfigs[initialization].push_back({observable, circuitId});

    std::vector<std::filesystem::path> topologyPaths;
    std::vector<std::filesystem::path> faultOutcomePaths;
    for (const NoisePlacement placement : {NoisePlacement::before, NoisePlacement::after}) {
        RESET_CACHE = true;
        Encoding encoding("RotatedSurfaceCode(3)", "StabilizerState");
        Noise noise(
            "Depolarizing[CircuitLevel]",
            {0.001, 0.001, 1},
            "ChannelInfidelity(WRST)",
            placement);
        encoding().Initialize(
            circuitLayouts,
            initializationObservableConfigs,
            noise,
            false,
            false,
            "StabilizerState");
        noise.localization().Initialize(encoding, noise);
        noise.localization().ConstructNoiseMap(encoding, noise);

        Decoding coldDecoding({"MWPM"});
        ASSERT_NO_THROW(coldDecoding.Initialize(encoding, noise, circuitId));

        const std::filesystem::path topologyPath =
            BuildMWPMTopologyCacheRoot(
                encoding(), noise, circuitId, initialization, observable) /
            "Topology.bin";
        const std::filesystem::path faultOutcomesPath =
            BuildFaultOutcomeCachePath(
                encoding(), noise, circuitId, initialization, observable);
        ASSERT_TRUE(std::filesystem::exists(topologyPath));
        ASSERT_TRUE(std::filesystem::exists(faultOutcomesPath));
        EXPECT_NE(
            topologyPath.string().find("NoisePlacement/" + NoisePlacementToString(placement)),
            std::string::npos);
        EXPECT_NE(
            faultOutcomesPath.string().find("NoisePlacement/" + NoisePlacementToString(placement)),
            std::string::npos);
        topologyPaths.push_back(topologyPath);
        faultOutcomePaths.push_back(faultOutcomesPath);

        RESET_CACHE = false;
        std::filesystem::remove(faultOutcomesPath);
        ASSERT_FALSE(std::filesystem::exists(faultOutcomesPath));

        Decoding warmDecoding({"MWPM"});
        ASSERT_NO_THROW(warmDecoding.Initialize(encoding, noise, circuitId));
        EXPECT_TRUE(std::filesystem::exists(topologyPath));
        EXPECT_FALSE(std::filesystem::exists(faultOutcomesPath))
            << "warm MWPM initialization should use its placement-specific topology cache";
    }

    ASSERT_EQ(topologyPaths.size(), 2u);
    EXPECT_NE(topologyPaths[0], topologyPaths[1]);
    EXPECT_NE(faultOutcomePaths[0], faultOutcomePaths[1]);
    EXPECT_TRUE(std::filesystem::exists(topologyPaths[0]));
    EXPECT_TRUE(std::filesystem::exists(topologyPaths[1]));
}

///////////////////////////////////////////
/// @brief MWPM decodes a two-detector fault outcome into logical flips.
///////////////////////////////////////////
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

    const auto result = decoding.Decode({detectorA, detectorB});
    ASSERT_TRUE(result.contains("MWPM"));
    ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
    EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'Z'});
}

///////////////////////////////////////////
/// @brief Multi-detector decompositions carry logical parity once.
///////////////////////////////////////////
TEST_F(DecodingTest, MWPMMultiDetectorOutcomeDoesNotCancelLogicalParity) {
    Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
    Detector detectorB{{QubitCoordinates{1, 0}, {0}}};
    Detector detectorC{{QubitCoordinates{10, 0}, {0}}};
    Detector detectorD{{QubitCoordinates{11, 0}, {0}}};
    FaultEvent faultEvent;
    faultEvent.faultOperationType = "X";
    faultEvent.circuitLocation = {0, "I", {QubitCoordinates{0, 0}}};
    faultEvent.outcomes.push_back({
        0.1,
        {detectorA, detectorB, detectorC, detectorD},
        {{QubitCoordinates{0}, {'Z'}}}});

    Noise noise("Depolarizing", {0.001, 0.01, 2});
    Decoding decoding({"MWPM"});
    decoding.Initialize({faultEvent}, noise);

    const auto result = decoding.Decode({detectorA, detectorB, detectorC, detectorD});
    ASSERT_TRUE(result.contains("MWPM"));
    ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}))
        << "Logical parity on every decomposed pair toggles twice for a four-detector fault.";
    EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'Z'});
}

///////////////////////////////////////////
/// @brief MWPM refresh updates weights for a new noise parameter and still decodes.
///////////////////////////////////////////
TEST_F(DecodingTest, MWPMRefreshDecoderWeightsPreservesDecode) {
    const ScopedDecodingResourcesRoot resourcesRoot(
        std::filesystem::temp_directory_path() / "FaultSimDecodingRefreshTest");
    RESET_CACHE = true;
    LOGGING = Logging::NONE;

    const std::string circuitId = "MWPMRefreshDecoderWeights";
    std::unordered_map<std::string, CircuitLayout> circuitLayouts;
    circuitLayouts[circuitId] = {{{"I", {QubitCoordinates{0, 0}}}}};

    const PauliEigenstate initialization{{QubitCoordinates{0, 0}, {'Z', true}}};
    const PauliOperator observable{false, {{QubitCoordinates{0, 0}, 'Z'}}};
    std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>
        initializationObservableConfigs;
    initializationObservableConfigs[initialization].push_back({observable, circuitId});

    Encoding encoding("RotatedSurfaceCode(3)", "StabilizerState");
    Noise noise("Depolarizing[CircuitLevel]", {0.001, 0.01, 2});
    encoding().Initialize(
        circuitLayouts,
        initializationObservableConfigs,
        noise,
        false,
        false,
        "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);

    Decoding decoding({"MWPM"});
    ASSERT_NO_THROW(decoding.Initialize(encoding, noise, circuitId));
    const auto beforeRefresh = decoding.Decode({});

    noise.localization().UpdateNoiseParameter(0.005, 0);
    noise.localization().ConstructNoiseMap(encoding, noise);
    EXPECT_NO_THROW(decoding.RefreshDecoderWeights(encoding, noise, circuitId));

    const auto afterRefresh = decoding.Decode({});
    EXPECT_EQ(afterRefresh, beforeRefresh);
}

TEST_F(DecodingTest, MWPMUsesActiveLocalizedProbabilitiesAndRejectsIncompleteTopology) {
    const std::string noiseFilename =
        "test_mwpm_active_localized_probabilities.json";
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
    const CircuitLayout circuitLayout = {
        {{"H", {firstQubit}}, {"X", {secondQubit}}}};
    const PauliEigenstate initialization{
        {firstQubit, {'Z', true}},
        {secondQubit, {'Z', true}}};
    const PauliOperator observable{
        false,
        {{firstQubit, 'Z'}, {secondQubit, 'Z'}}};
    const std::unordered_map<std::string, CircuitLayout> circuitLayouts = {
        {circuitIdentifier, circuitLayout}};
    const std::unordered_map<
        PauliEigenstate,
        std::vector<std::pair<PauliOperator, std::string>>>
        initializationObservableConfigs = {
        {initialization, {{observable, circuitIdentifier}}}};

    Encoding encoding("None", "StabilizerState");
    Noise noise(
        noiseFilename,
        {0.001, 0.1, 2},
        "ChannelInfidelity(WRST)");
    encoding().Initialize(
        circuitLayouts,
        initializationObservableConfigs,
        noise,
        false,
        false,
        "StabilizerState");
    noise.localization().Initialize(encoding, noise);

    const Detector detector{{firstQubit, {0}}};
    FaultEvent emptyParityEvent;
    emptyParityEvent.faultOperationType = "X";
    emptyParityEvent.circuitLocation = {0, "H", {firstQubit}};
    emptyParityEvent.outcomes.push_back({1.0, {detector}, {}});

    FaultEvent logicalParityEvent;
    logicalParityEvent.faultOperationType = "X";
    logicalParityEvent.circuitLocation = {0, "X", {secondQubit}};
    logicalParityEvent.outcomes.push_back(
        {1.0, {detector}, {{QubitCoordinates{0}, {'X'}}}});

    Decoding incompleteDecoding({"MWPM"});
    EXPECT_THROW(
        incompleteDecoding.Initialize({emptyParityEvent}, noise),
        std::runtime_error);

    Decoding decoding({"MWPM"});
    ASSERT_NO_THROW(
        decoding.Initialize(
            {emptyParityEvent, logicalParityEvent},
            noise));

    const auto result = decoding.Decode({detector});
    ASSERT_TRUE(result.contains("MWPM"));
    ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
    EXPECT_EQ(
        result.at("MWPM").at(QubitCoordinates{0}),
        std::vector<char>{'X'});

    std::filesystem::remove(NOISE_CONFIG_DIR / noiseFilename);
}

///////////////////////////////////////////
/// @brief MWPM decodes one-detector outcomes through the boundary.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief MWPM keeps same-endpoint logical parities as separate edge classes.
///////////////////////////////////////////
TEST_F(DecodingTest, MWPMSameEndpointEqualWeightPrefersEmptyLogicalParity) {
    Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
    const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 0},
        1.0,
        {});
    const FaultEvent logicalParityEvent = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 1},
        1.0,
        {{QubitCoordinates{0}, {'X'}}});

    Encoding encoding("None", "StabilizerState");
    Noise noise(
        "Depolarizing(X:1|Y:0|Z:0)[GateLevel]",
        {0.001, 0.01, 2});
    InitializeDecoderNoiseSchedule(
        encoding,
        noise,
        {QubitCoordinates{0, 0}, QubitCoordinates{0, 1}});
    Decoding decoding({"MWPM"});
    decoding.Initialize({emptyParityEvent, logicalParityEvent}, noise);

    const auto result = decoding.Decode({detectorA});
    ASSERT_TRUE(result.contains("MWPM"));
    EXPECT_TRUE(result.at("MWPM").empty());
}

///////////////////////////////////////////
/// @brief MWPM chooses the lower-weight logical parity class for same endpoints.
///////////////////////////////////////////
TEST_F(DecodingTest, MWPMSameEndpointLowerWeightLogicalParityWins) {
    Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
    const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 0},
        0.01,
        {});
    const FaultEvent logicalParityEvent = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 1},
        1.0,
        {{QubitCoordinates{0}, {'X'}}});

    Encoding encoding("None", "StabilizerState");
    Noise noise(
        "Depolarizing(X:1|Y:0|Z:0)[GateLevel]",
        {0.001, 0.01, 2});
    InitializeDecoderNoiseSchedule(
        encoding,
        noise,
        {QubitCoordinates{0, 0}, QubitCoordinates{0, 1}});
    Decoding decoding({"MWPM"});
    decoding.Initialize({emptyParityEvent, logicalParityEvent}, noise);

    const auto result = decoding.Decode({detectorA});
    ASSERT_TRUE(result.contains("MWPM"));
    ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}));
    EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});
}

///////////////////////////////////////////
/// @brief Diagnostic probe: equivalent MWPM edge probabilities should merge by total probability.
///////////////////////////////////////////
TEST_F(DecodingTest, DiagnosticMWPMEquivalentEdgeProbabilitiesShouldCombine) {
    Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
    const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 0},
        0.30,
        {});
    const FaultEvent logicalParityEventA = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 1},
        0.16,
        {{QubitCoordinates{0}, {'X'}}});
    const FaultEvent logicalParityEventB = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 1},
        0.16,
        {{QubitCoordinates{0}, {'X'}}});

    Encoding encoding("None", "StabilizerState");
    Noise noise(
        "Depolarizing(X:1|Y:0|Z:0)[GateLevel]",
        {0.001, 0.01, 2});
    InitializeDecoderNoiseSchedule(
        encoding,
        noise,
        {QubitCoordinates{0, 0}, QubitCoordinates{0, 1}});
    Decoding decoding({"MWPM"});
    decoding.Initialize({emptyParityEvent, logicalParityEventA, logicalParityEventB}, noise);

    const auto result = decoding.Decode({detectorA});
    ASSERT_TRUE(result.contains("MWPM"));
    ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}))
        << "Diagnostic: duplicate logical-parity columns are not combining enough probability "
        << "to beat a single less-likely empty-parity edge.";
    EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});
}

TEST_F(DecodingTest, DiagnosticMWPMDistinctParentsOnEquivalentEdgeShouldCombine) {
    Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
    const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 0},
        0.30,
        {});
    const FaultEvent logicalParityEventA = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 1},
        0.20,
        {{QubitCoordinates{0}, {'X'}}});
    const FaultEvent logicalParityEventB = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 2},
        0.20,
        {{QubitCoordinates{0}, {'X'}}});

    Encoding encoding("None", "StabilizerState");
    Noise noise(
        "Depolarizing(X:1|Y:0|Z:0)[GateLevel]",
        {0.001, 0.01, 2});
    InitializeDecoderNoiseSchedule(
        encoding,
        noise,
        {
            QubitCoordinates{0, 0},
            QubitCoordinates{0, 1},
            QubitCoordinates{0, 2}});
    Decoding decoding({"MWPM"});
    decoding.Initialize({emptyParityEvent, logicalParityEventA, logicalParityEventB}, noise);

    const auto result = decoding.Decode({detectorA});
    ASSERT_TRUE(result.contains("MWPM"));
    ASSERT_TRUE(result.at("MWPM").contains(QubitCoordinates{0}))
        << "Equivalent edges from distinct physical parent events should combine, not use only "
        << "the single strongest parent probability.";
    EXPECT_EQ(result.at("MWPM").at(QubitCoordinates{0}), std::vector<char>{'X'});
}

///////////////////////////////////////////
/// @brief MWPM same-endpoint equal-weight tie handling is input-order independent.
///////////////////////////////////////////
TEST_F(DecodingTest, MWPMSameEndpointTieIsIndependentOfFaultEventOrder) {
    Detector detectorA{{QubitCoordinates{0, 0}, {0}}};
    const FaultEvent emptyParityEvent = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 0},
        1.0,
        {});
    const FaultEvent logicalParityEvent = BuildSingleDetectorMwpmFaultEvent(
        detectorA,
        QubitCoordinates{0, 1},
        1.0,
        {{QubitCoordinates{0}, {'X'}}});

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
    EXPECT_TRUE(emptyFirstResult.at("MWPM").empty());
}

///////////////////////////////////////////
/// @brief MWPM decomposes even multi-detector outcomes into nearest pairs.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief MWPM pairs the leftover detector in odd multi-detector outcomes to boundary.
///////////////////////////////////////////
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

///////////////////////////////////////////
/// @brief MWPM decodes a known subset from a large fault-event set.
///////////////////////////////////////////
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
