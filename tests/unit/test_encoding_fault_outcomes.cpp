////////////////////////////////////////////////////////////
/// @file test_encoding_fault_outcomes.cpp
/// @brief Unit tests for ErrorCorrectionCodeBase fault-outcome cache I/O.
////////////////////////////////////////////////////////////

#include <Simulation/Encoding/EncodingBase.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <gtest/gtest.h>
#include <test_paths.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <vector>

class FaultOutcomesIoTestAccessor : public ErrorCorrectionCodeBase {
  public:
    FaultOutcomesIoTestAccessor()
        : ErrorCorrectionCodeBase("SteaneCode(1|3)") {}

    std::unordered_map<std::string, std::unordered_map<QubitCoordinates, std::int8_t>> DecodeLogicalRegisters(
        Decoding& decoding,
        const Simulator& state,
        const PauliOperator& observable) override {
      (void)(decoding);
      (void)(state);
      (void)(observable);
      return {};
    }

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
    std::vector<Detector> ExtractDetectorFlips(
        const Simulator& state) const override {
      (void)(state);
      return {};
    }

    std::unordered_map<QubitCoordinates, std::vector<char>> ExtractObservableFlips(
        const Simulator& state,
        const PauliEigenstate& referenceInitialization) const override {
      (void)(state);
      (void)(referenceInitialization);
      return {};
    }

  public:
    using ErrorCorrectionCodeBase::LoadFaultOutcomes;
    using ErrorCorrectionCodeBase::SaveFaultOutcomes;
};

bool ExpectDetectorsEqual(
    const Detector& lhs,
    const Detector& rhs) {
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

bool ExpectFaultOutcomesEqual(
    const FaultOutcome& lhs,
    const FaultOutcome& rhs) {
  if (std::abs(lhs.probability - rhs.probability) > 1e-12 ||
      lhs.branchId != rhs.branchId) {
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

bool ExpectFaultEventsEqual(
    const FaultEvent& lhs,
    const FaultEvent& rhs) {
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

void ExpectFaultEventVectorsEqual(
    const std::vector<FaultEvent>& lhs,
    const std::vector<FaultEvent>& rhs) {
  ASSERT_EQ(lhs.size(), rhs.size());
  for (std::size_t eventIndex = 0; eventIndex < lhs.size(); ++eventIndex) {
    EXPECT_TRUE(ExpectFaultEventsEqual(lhs[eventIndex], rhs[eventIndex]))
        << "Fault event mismatch at index " << eventIndex;
  }
}

Detector MakeDetector(
    QubitCoordinates qubitCoordinates,
    std::vector<std::uint64_t> measurementCycles,
    DetectorFamily family = DetectorFamily::Generic) {
  Detector detector;
  detector.family = family;
  detector.emplace(std::move(qubitCoordinates), std::move(measurementCycles));
  return detector;
}

std::vector<FaultEvent> BuildSampleFaultEvents() {
  std::vector<FaultEvent> faultEvents;

  {
    FaultEvent faultEvent;
    faultEvent.faultOperationType = "Depolarizing_X";
    faultEvent.circuitLocation = {
        7,
        "CX",
        {QubitCoordinates{0, 1}, QubitCoordinates{2, 3, 4}}};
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

class FaultOutcomesIoTest : public ::testing::Test {
  protected:
    void SetUp() override {
      ApplyTestPathRedirects();
      cacheDir = GetEncodingsPath() / "FaultOutcomesIoTest";
      std::filesystem::create_directories(cacheDir);
    }

    void TearDown() override {
      std::filesystem::remove_all(cacheDir);
    }

    std::filesystem::path CachePath(
        const std::string& filename) const {
      return cacheDir / filename;
    }

    std::filesystem::path cacheDir;
};

TEST_F(FaultOutcomesIoTest, RoundTripEmptyFaultOutcomes) {
  const std::filesystem::path cachePath = CachePath("FaultOutcomes_empty.bin");
  const std::vector<FaultEvent> originalFaultEvents;

  FaultOutcomesIoTestAccessor::SaveFaultOutcomes(cachePath, originalFaultEvents);
  ASSERT_TRUE(std::filesystem::exists(cachePath));

  const std::vector<FaultEvent> loadedFaultEvents =
      FaultOutcomesIoTestAccessor::LoadFaultOutcomes(cachePath);
  ExpectFaultEventVectorsEqual(loadedFaultEvents, originalFaultEvents);
}

TEST_F(FaultOutcomesIoTest, RoundTripSampleFaultOutcomes) {
  const std::filesystem::path cachePath = CachePath("FaultOutcomes_sample.bin");
  const std::vector<FaultEvent> originalFaultEvents = BuildSampleFaultEvents();

  FaultOutcomesIoTestAccessor::SaveFaultOutcomes(cachePath, originalFaultEvents);
  const std::vector<FaultEvent> loadedFaultEvents =
      FaultOutcomesIoTestAccessor::LoadFaultOutcomes(cachePath);
  ExpectFaultEventVectorsEqual(loadedFaultEvents, originalFaultEvents);
}

TEST_F(FaultOutcomesIoTest, OverwriteExistingCacheFile) {
  const std::filesystem::path cachePath = CachePath("FaultOutcomes_overwrite.bin");
  const std::vector<FaultEvent> firstFaultEvents = BuildSampleFaultEvents();
  const std::vector<FaultEvent> secondFaultEvents;

  FaultOutcomesIoTestAccessor::SaveFaultOutcomes(cachePath, firstFaultEvents);
  FaultOutcomesIoTestAccessor::SaveFaultOutcomes(cachePath, secondFaultEvents);

  const std::vector<FaultEvent> loadedFaultEvents =
      FaultOutcomesIoTestAccessor::LoadFaultOutcomes(cachePath);
  ExpectFaultEventVectorsEqual(loadedFaultEvents, secondFaultEvents);
}

TEST_F(FaultOutcomesIoTest, RejectsCorruptFile) {
  const std::filesystem::path cachePath = CachePath("FaultOutcomes_corrupt.bin");
  std::ofstream file(cachePath, std::ios::binary);
  const std::uint8_t garbage = 0;
  file.write(reinterpret_cast<const char*>(&garbage), sizeof(garbage));
  file.close();

  EXPECT_THROW(
      FaultOutcomesIoTestAccessor::LoadFaultOutcomes(cachePath),
      std::runtime_error);
}
