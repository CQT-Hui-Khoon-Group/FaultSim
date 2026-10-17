////////////////////////////////////////////////////////////
/// @file test_encoding_fault_outcomes.cpp
/// @brief Unit tests for ErrorCorrectionCodeBase fault-outcome cache I/O.
///
/// Checks binary fault-outcome persistence using isolated cache fixtures.
/// Round trips, replacement and corrupt inputs exercise the storage contract
/// without relying on a previously trained decoder.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/EncodingBase.hpp>
#include <Simulation/Circuit/Memory.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <test_paths.hpp>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Aggregate requests retain owned constituent tables across cold and warm retrievals.
////////////////////////////////////////////////////////////
TEST(FaultOutcomeContexts, RetainsEveryMemoryPreparation) {
  Memory memory("Memory(AVG)", "Depolarizing[CodeCapacity]", {0.001, 0.001, 1},
      "ChannelInfidelity(WRST)", "RepetitionCode(Z|3)", {"Native"}, "StabilizerState", false);
  auto& code = dynamic_cast<ErrorCorrectionCodeBase&>(memory.encoding());
  const auto tables = code.GetFaultOutcomeContextTables(memory.noise, "Memory(AVG)");
  ASSERT_EQ(tables.size(), 6U);
  std::set<std::string> identifiers;
  for (const auto& [initialization, observable, id, events] : tables) {
    identifiers.insert(id);
    ASSERT_FALSE(events.empty());
    const auto individual = code.GetFaultOutcomes(memory.noise, id);
    ASSERT_EQ(events.size(), individual.size());
    for (std::size_t i = 0; i < events.size(); ++i) {
      EXPECT_EQ(events[i].circuitLocation, individual[i].circuitLocation);
      EXPECT_EQ(events[i].faultOperationType, individual[i].faultOperationType);
      ASSERT_EQ(events[i].outcomes.size(), individual[i].outcomes.size());
      for (std::size_t j = 0; j < events[i].outcomes.size(); ++j) {
        EXPECT_DOUBLE_EQ(events[i].outcomes[j].probability, individual[i].outcomes[j].probability);
        EXPECT_EQ(events[i].outcomes[j].detectors, individual[i].outcomes[j].detectors);
        EXPECT_EQ(events[i].outcomes[j].observables, individual[i].outcomes[j].observables);
      }
    }
  }
  EXPECT_EQ(identifiers.size(), 6U);
  EXPECT_THROW(code.GetFaultOutcomes(memory.noise, "Memory(AVG)"), std::invalid_argument);
  Memory warm("Memory(AVG)", "Depolarizing[CodeCapacity]", {0.001, 0.001, 1},
      "ChannelInfidelity(WRST)", "RepetitionCode(Z|3)", {"Native", "MWPM"}, "StabilizerState", false);
  const auto loaded = dynamic_cast<ErrorCorrectionCodeBase&>(warm.encoding()).GetFaultOutcomeContextTables(warm.noise, "Memory(AVG)");
  ASSERT_EQ(loaded.size(), tables.size());
  for (std::size_t i = 0; i < tables.size(); ++i) {
    EXPECT_EQ(std::get<2>(loaded[i]), std::get<2>(tables[i]));
    EXPECT_EQ(std::get<3>(loaded[i]).size(), std::get<3>(tables[i]).size());
  }
  const auto result = warm.Run("StabilizerState");
  EXPECT_EQ(result.acceptedTrials.at("MWPM").size(), 6U);
}

////////////////////////////////////////////////////////////
/// @brief Equivalent probes contribute each physical fault probability once.
////////////////////////////////////////////////////////////
TEST(FaultOutcomeContexts, EquivalentContextsDoNotDuplicateProbability) {
  Encoding encoding("RepetitionCode(Z|3)");
  Noise noise("Depolarizing[CodeCapacity]", {0.001, 0.001, 1});
  const PauliEigenstate initialization{{{0}, {'Z', true}}};
  const PauliOperator observable{false, {}};
  const CircuitLayout layout = {{{"I", {{0}}}}};
  encoding().Initialize({{"A", layout}, {"B", layout}},
      {{initialization, {{observable, "A"}, {observable, "B"}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  auto& code = dynamic_cast<ErrorCorrectionCodeBase&>(encoding());
  const auto tables = code.GetFaultOutcomeContextTables(noise, "");
  ASSERT_EQ(tables.size(), 2U);
  const auto combined = code.GetFaultOutcomes(noise, "");
  const auto& single = std::get<3>(tables.front());
  ASSERT_FALSE(single.empty());
  ASSERT_EQ(combined.size(), single.size());
  for (std::size_t i = 0; i < single.size(); ++i) {
    ASSERT_EQ(combined[i].outcomes.size(), single[i].outcomes.size());
    for (std::size_t j = 0; j < single[i].outcomes.size(); ++j)
      EXPECT_DOUBLE_EQ(combined[i].outcomes[j].probability, single[i].outcomes[j].probability);
  }
}

////////////////////////////////////////////////////////////
/// @brief Concrete I/O-only encoding probe; decoding and extraction overrides return empty results.
////////////////////////////////////////////////////////////
class FaultOutcomesIoTestAccessor : public ErrorCorrectionCodeBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Construct the minimal concrete error-correction object used only for outcome I/O.
    ////////////////////////////////////////////////////////////
    FaultOutcomesIoTestAccessor() : ErrorCorrectionCodeBase("SteaneCode(1|3)") {
    }

    ////////////////////////////////////////////////////////////
    /// @brief Rejects circuit construction because this fixture only tests fault-outcome I/O.
    ///
    /// @param noise Unused noise description.
    /// @throws std::logic_error Always, because circuit construction is outside this probe.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise& noise) override {
      (void)noise;
      throw std::logic_error("I/O probe does not construct circuits.");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Rejects state preparation because the I/O tests do not execute quantum states.
    ///
    /// @param initialization Unused logical preparation.
    /// @param noise Unused noise description.
    /// @param simulatorIdentifier Unused backend identifier.
    /// @return Never returns a simulator; this probe always throws.
    /// @throws std::logic_error Always, because state preparation is outside this probe.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(const PauliEigenstate& initialization, Noise& noise, const std::string& simulatorIdentifier)
        override {
      (void)initialization;
      (void)noise;
      (void)simulatorIdentifier;
      throw std::logic_error("I/O probe does not prepare states.");
    }

    ////////////////////////////////////////////////////////////
    /// @brief Constructs an empty probe for the required encoding clone interface.
    ///
    /// @return Fresh I/O probe without an initialized circuit or simulator state.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override {
      return std::make_unique<FaultOutcomesIoTestAccessor>();
    }

    ////////////////////////////////////////////////////////////
    /// @brief Provide the unused decoding override required by the I/O-only fixture.
    ///
    /// @param decoding Decoder collection used by the fixture. Unused in this fixture.
    /// @param state Simulator state to inspect or evolve. Unused in this fixture.
    /// @param observable Signed logical Pauli observable. Unused in this fixture.
    /// @param initialization Logical preparation. Unused in this fixture.
    /// @return Empty decoder/register map; all inputs are unused.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t, ProjectHash<QubitCoordinates>>> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable,
        const PauliEigenstate& initialization = {}) override {
      (void)(decoding);
      (void)(state);
      (void)(observable);
      (void)(initialization);
      return {};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Provide the unused expectation override required by the I/O-only fixture.
    ///
    /// @param decoding Decoder collection used by the fixture. Unused in this fixture.
    /// @param state Simulator state to inspect or evolve. Unused in this fixture.
    /// @param initialization Logical preparation map. Unused in this fixture.
    /// @param observable Signed logical Pauli observable. Unused in this fixture.
    /// @return Empty expectation map; all inputs are unused.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> DecodeObservableExpectations(
        Decoding& decoding,
        const Simulator& state,
        const PauliEigenstate& initialization,
        const PauliOperator& observable) override {
      (void)(decoding);
      (void)(state);
      (void)(initialization);
      (void)(observable);
      return {};
    }

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Provide the unused detector override required by the I/O-only fixture.
    ///
    /// @param state Simulator state to inspect or evolve. Unused in this fixture.
    /// @return Empty detector vector; state is unused.
    ////////////////////////////////////////////////////////////
    std::vector<Detector> ExtractDetectorFlips(const Simulator& state) const override {
      (void)(state);
      return {};
    }

    ////////////////////////////////////////////////////////////
    /// @brief Provide the unused logical-flip override required by the I/O-only fixture.
    ///
    /// @param state Simulator state to inspect or evolve. Unused in this fixture.
    /// @param referenceInitialization Reference logical preparation; unused by the I/O stub.
    /// @return Empty logical-flip map; inputs are unused.
    ////////////////////////////////////////////////////////////
    std::unordered_map<QubitCoordinates, std::vector<char>, ProjectHash<QubitCoordinates>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override {
      (void)(state);
      (void)(referenceInitialization);
      return {};
    }

  public:
    ////////////////////////////////////////////////////////////
    /// @brief Expose fault-outcome loading for persistence tests.
    ///
    /// @copydetails ErrorCorrectionCodeBase::LoadFaultOutcomes
    ////////////////////////////////////////////////////////////
    using ErrorCorrectionCodeBase::LoadFaultOutcomes;

    ////////////////////////////////////////////////////////////
    /// @brief Expose fault-outcome saving for persistence tests.
    ///
    /// @copydetails ErrorCorrectionCodeBase::SaveFaultOutcomes
    ////////////////////////////////////////////////////////////
    using ErrorCorrectionCodeBase::SaveFaultOutcomes;
};

////////////////////////////////////////////////////////////
/// @brief Compare detector family, coordinates, and measurement cycles.
///
/// @param lhs First record or sequence.
/// @param rhs Second record or sequence.
/// @return True when both detector records match.
////////////////////////////////////////////////////////////
bool ExpectDetectorsEqual(const Detector& lhs, const Detector& rhs) {
  if (lhs.family != rhs.family || lhs.size() != rhs.size()) {
    return false;
  }
  for (const auto& [qubitCoordinates, measurementCycles] : lhs) {
    const auto rhsIt = rhs.find(qubitCoordinates);
    if (rhsIt == rhs.end() || rhsIt->second != measurementCycles) {
      return false;
    }
  }
  return true;
}

////////////////////////////////////////////////////////////
/// @brief Compare outcome probabilities within 1e-12 and compare branch, detector, and logical labels.
///
/// @param lhs First record or sequence.
/// @param rhs Second record or sequence.
/// @return True when all compared outcome fields match.
////////////////////////////////////////////////////////////
bool ExpectFaultOutcomesEqual(const FaultOutcome& lhs, const FaultOutcome& rhs) {
  if (std::abs(lhs.probability - rhs.probability) > 1e-12 || lhs.branchId != rhs.branchId) {
    return false;
  }
  if (lhs.detectors.size() != rhs.detectors.size()) {
    return false;
  }
  for (std::size_t detectorIndex = 0; detectorIndex < lhs.detectors.size(); ++detectorIndex) {
    if (!ExpectDetectorsEqual(lhs.detectors[detectorIndex], rhs.detectors[detectorIndex])) {
      return false;
    }
  }
  if (lhs.observables.size() != rhs.observables.size()) {
    return false;
  }
  for (const auto& [qubitCoordinates, flips] : lhs.observables) {
    const auto rhsIt = rhs.observables.find(qubitCoordinates);
    if (rhsIt == rhs.observables.end() || rhsIt->second != flips) {
      return false;
    }
  }
  return true;
}

////////////////////////////////////////////////////////////
/// @brief Compare fault labels, physical locations, and ordered outcomes.
///
/// @param lhs First record or sequence.
/// @param rhs Second record or sequence.
/// @return True when both fault events match.
////////////////////////////////////////////////////////////
bool ExpectFaultEventsEqual(const FaultEvent& lhs, const FaultEvent& rhs) {
  if (lhs.faultOperationType != rhs.faultOperationType) {
    return false;
  }
  if (!(lhs.circuitLocation == rhs.circuitLocation)) {
    return false;
  }
  if (lhs.outcomes.size() != rhs.outcomes.size()) {
    return false;
  }
  for (std::size_t outcomeIndex = 0; outcomeIndex < lhs.outcomes.size(); ++outcomeIndex) {
    if (!ExpectFaultOutcomesEqual(lhs.outcomes[outcomeIndex], rhs.outcomes[outcomeIndex])) {
      return false;
    }
  }
  return true;
}

////////////////////////////////////////////////////////////
/// @brief Assert element-by-element equality of ordered fault-event vectors.
///
/// @param lhs First record or sequence.
/// @param rhs Second record or sequence.
////////////////////////////////////////////////////////////
void ExpectFaultEventVectorsEqual(const std::vector<FaultEvent>& lhs, const std::vector<FaultEvent>& rhs) {
  ASSERT_EQ(lhs.size(), rhs.size());
  for (std::size_t eventIndex = 0; eventIndex < lhs.size(); ++eventIndex) {
    EXPECT_TRUE(ExpectFaultEventsEqual(lhs[eventIndex], rhs[eventIndex]))
        << "Fault event mismatch at index " << eventIndex;
  }
}

////////////////////////////////////////////////////////////
/// @brief Construct a detector from one coordinate and its measurement cycles.
///
/// @param qubitCoordinates Detector qubit coordinate.
/// @param measurementCycles Measurement-cycle indices defining the detector.
/// @param family Detector family.
/// @return Detector carrying the requested family and incidence.
////////////////////////////////////////////////////////////
Detector MakeDetector(
    QubitCoordinates qubitCoordinates,
    std::vector<std::uint64_t> measurementCycles,
    DetectorFamily family = DetectorFamily::Generic) {
  Detector detector;
  detector.family = family;
  detector.emplace(std::move(qubitCoordinates), std::move(measurementCycles));
  return detector;
}

////////////////////////////////////////////////////////////
/// @brief Build nontrivial detector/logical outcome records for binary round-trip tests.
///
/// @return Fault-event fixture spanning multiple labels, detector families, and branches.
////////////////////////////////////////////////////////////
std::vector<FaultEvent> BuildSampleFaultEvents() {
  std::vector<FaultEvent> faultEvents;

  {
    FaultEvent faultEvent;
    faultEvent.faultOperationType = "Depolarizing_X";
    faultEvent.circuitLocation = {7, "CX", {QubitCoordinates{0, 1}, QubitCoordinates{2, 3, 4}}};
    FaultOutcome faultOutcome;
    faultOutcome.probability = 0.25;
    faultOutcome.detectors.push_back(MakeDetector({1, 2}, {3, 4}, DetectorFamily::XCheck));
    faultOutcome.detectors.push_back(MakeDetector({5, 6}, {8}, DetectorFamily::ZCheck));
    faultOutcome.observables.emplace(QubitCoordinates{0}, std::vector<char>{'X', 'Z'});
    faultOutcome.observables.emplace(QubitCoordinates{9, 10}, std::vector<char>{'Y'});
    faultEvent.outcomes.push_back(std::move(faultOutcome));
    faultEvents.push_back(std::move(faultEvent));
  }

  {
    FaultEvent faultEvent;
    faultEvent.faultOperationType = "LatticeZ";
    faultEvent.circuitLocation = {42, "Boundary", {QubitCoordinates{11}}};
    FaultOutcome firstOutcome;
    firstOutcome.probability = 0.1;
    firstOutcome.detectors.push_back(MakeDetector({11}, {42}));
    FaultOutcome secondOutcome;
    secondOutcome.probability = 0.9;
    secondOutcome.branchId = 1;
    secondOutcome.detectors.push_back(MakeDetector({12, 13}, {7, 8, 9}));
    secondOutcome.observables.emplace(QubitCoordinates{3}, std::vector<char>{'Z'});
    faultEvent.outcomes.push_back(std::move(firstOutcome));
    faultEvent.outcomes.push_back(std::move(secondOutcome));
    faultEvents.push_back(std::move(faultEvent));
  }

  return faultEvents;
}

////////////////////////////////////////////////////////////
/// @brief Fixture providing an isolated directory for fault-outcome cache round trips.
////////////////////////////////////////////////////////////
class FaultOutcomesIoTest : public ::testing::Test {
  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Initialize the per-test fixtures and test environment.
    ////////////////////////////////////////////////////////////
    void SetUp() override {
      ApplyTestPathRedirects();
      cacheDir = GetEncodingsPath() / "FaultOutcomesIoTest";
      std::filesystem::create_directories(cacheDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Remove this fixture's cache directory.
    ////////////////////////////////////////////////////////////
    void TearDown() override {
      std::filesystem::remove_all(cacheDir);
    }

    ////////////////////////////////////////////////////////////
    /// @brief Resolve a filename beneath this fixture's outcome-cache directory.
    ///
    /// @param filename Fixture filename.
    /// @return Fixture cache path.
    ////////////////////////////////////////////////////////////
    std::filesystem::path CachePath(const std::string& filename) const {
      return cacheDir / filename;
    }

    ////////////////////////////////////////////////////////////
    /// @brief Directory holding this fixture's fault-outcome cache files.
    ////////////////////////////////////////////////////////////
    std::filesystem::path cacheDir;
};

////////////////////////////////////////////////////////////
/// @brief Verify round trip empty fault outcomes.
////////////////////////////////////////////////////////////
TEST_F(FaultOutcomesIoTest, RoundTripEmptyFaultOutcomes) {
  const std::filesystem::path cachePath = CachePath("FaultOutcomes_empty.bin");
  const std::vector<FaultEvent> originalFaultEvents;

  FaultOutcomesIoTestAccessor::SaveFaultOutcomes(cachePath, originalFaultEvents);
  ASSERT_TRUE(std::filesystem::exists(cachePath));

  const std::vector<FaultEvent> loadedFaultEvents = FaultOutcomesIoTestAccessor::LoadFaultOutcomes(cachePath);
  ExpectFaultEventVectorsEqual(loadedFaultEvents, originalFaultEvents);
}

////////////////////////////////////////////////////////////
/// @brief Verify round trip sample fault outcomes.
////////////////////////////////////////////////////////////
TEST_F(FaultOutcomesIoTest, RoundTripSampleFaultOutcomes) {
  const std::filesystem::path cachePath = CachePath("FaultOutcomes_sample.bin");
  const std::vector<FaultEvent> originalFaultEvents = BuildSampleFaultEvents();

  FaultOutcomesIoTestAccessor::SaveFaultOutcomes(cachePath, originalFaultEvents);
  const std::vector<FaultEvent> loadedFaultEvents = FaultOutcomesIoTestAccessor::LoadFaultOutcomes(cachePath);
  ExpectFaultEventVectorsEqual(loadedFaultEvents, originalFaultEvents);
}

////////////////////////////////////////////////////////////
/// @brief Verify overwrite existing cache file.
////////////////////////////////////////////////////////////
TEST_F(FaultOutcomesIoTest, OverwriteExistingCacheFile) {
  const std::filesystem::path cachePath = CachePath("FaultOutcomes_overwrite.bin");
  const std::vector<FaultEvent> firstFaultEvents = BuildSampleFaultEvents();
  const std::vector<FaultEvent> secondFaultEvents;

  FaultOutcomesIoTestAccessor::SaveFaultOutcomes(cachePath, firstFaultEvents);
  FaultOutcomesIoTestAccessor::SaveFaultOutcomes(cachePath, secondFaultEvents);

  const std::vector<FaultEvent> loadedFaultEvents = FaultOutcomesIoTestAccessor::LoadFaultOutcomes(cachePath);
  ExpectFaultEventVectorsEqual(loadedFaultEvents, secondFaultEvents);
}

////////////////////////////////////////////////////////////
/// @brief Verify rejects corrupt file.
////////////////////////////////////////////////////////////
TEST_F(FaultOutcomesIoTest, RejectsCorruptFile) {
  const std::filesystem::path cachePath = CachePath("FaultOutcomes_corrupt.bin");
  std::ofstream file(cachePath, std::ios::binary);
  const std::uint8_t garbage = 0;
  file.write(reinterpret_cast<const char*>(&garbage), sizeof(garbage));
  file.close();

  EXPECT_THROW(FaultOutcomesIoTestAccessor::LoadFaultOutcomes(cachePath), std::runtime_error);
}
