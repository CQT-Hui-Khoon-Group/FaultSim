////////////////////////////////////////////////////////////
/// @file test_encoding_clifford_contract.cpp
/// @brief Logical Clifford contracts and surface-surgery fault/decoder integration checks.
///
/// Checks preparation, encoding, execution and readout together. Signed Pauli
/// preparations distinguish gates that agree only on the all-zero input. A
/// direct unencoded run is the reference; an accepted but incorrect logical
/// operation fails the test.
/// Surface-code cases also compare literal Clifford/reset fault calibration with
/// physical replay and matching recovery. A seeded brickwork circuit separately
/// checks fault-free detectors; an opt-in Bell ZZ test supplies exhaustive circuit-level recovery.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/RotatedSurfaceCode.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Utility/Operations.hpp>
#include <Simulation/Visualization/CircuitTrace.hpp>

#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Runs a noiseless logical gate through the complete encoding workflow.
///
/// @param scheme Concrete encoding identifier.
/// @param operation Logical single-qubit gate label.
/// @param preparation Signed Pauli eigenstate to prepare.
/// @param axis Pauli axis to read out.
/// @return Accepted projector expectation from the code's decoder: minimum-weight perfect matching (MWPM) for the
///         surface code, Native otherwise.
/// @throws std::runtime_error If the decoder has no accepted trial for the circuit.
////////////////////////////////////////////////////////////
static double RunLogicalGateContract(
    const std::string& scheme,
    const std::string& operation,
    const std::pair<char, bool>& preparation,
    const char axis) {
  const std::string id = "GateContract_" + operation;
  Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
  noise.localization().UpdateNoiseParameter(0.0, 0);
  Encoding encoding(scheme);
  const PauliEigenstate initialization{{{0}, preparation}};
  const PauliOperator observable{false, {{{0}, axis}}};
  encoding().Initialize(
      {{id, {{{operation, {{0}}}}}}}, {{initialization, {{observable, id}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
  const std::string decoderName = (scheme.starts_with("RotatedSurfaceCode") ? "MWPM" : NATIVE_DECODER_IDENTIFIER);
  Decoding decoding({decoderName});
  const auto results = encoding().Run(noise, decoding);
  const auto accepted = results.acceptedTrials.find(decoderName);
  if (accepted == results.acceptedTrials.end() || !accepted->second.contains(id)) {
    throw std::runtime_error("Noiseless Clifford attempt was rejected");
  }
  return accepted->second.at(id).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @brief Shared integration fixture for the logical Clifford contract.
///
/// This is an integration test because it crosses encoding, localization,
/// simulator and readout boundaries. Repetition encodings are included to make
/// their supported operations distinct from their explicitly rejected labels.
////////////////////////////////////////////////////////////
class EncodingCliffordContract : public ::testing::TestWithParam<std::string> {};

////////////////////////////////////////////////////////////
/// @brief Single-qubit operations match their unencoded action for every eigenstate and readout axis.
///
/// Repetition codes reject the labels they do not support.
////////////////////////////////////////////////////////////
TEST_P(EncodingCliffordContract, DeclaredSingleQubitVocabularyMatchesUnencodedAction) {
  std::vector<std::string> operations(SQ_CLIFFORD_OPERATIONS.begin(), SQ_CLIFFORD_OPERATIONS.end());
  operations.insert(operations.end(), {"S", "St", "SqrtX", "SqrtXt"});
  const std::string scheme = GetParam();
  std::sort(operations.begin(), operations.end());
  for (const std::string& operation : operations) {
    if (scheme.starts_with("RepetitionCode") && operation != "I" && operation != "X" && operation != "Y" &&
        operation != "Z" && operation != "S" && operation != "St") {
      SCOPED_TRACE(scheme + " " + operation);
      EXPECT_THROW(RunLogicalGateContract(scheme, operation, {'Z', true}, 'Z'), std::invalid_argument);
      continue;
    }
    for (const char inputAxis : {'X', 'Y', 'Z'}) {
      for (const bool positive : {false, true}) {
        for (const char outputAxis : {'X', 'Y', 'Z'}) {
          SCOPED_TRACE(
              scheme + " " + operation + " input=" + inputAxis + (positive ? "+" : "-") + " output=" + outputAxis);
          const double expected = RunLogicalGateContract("None", operation, {inputAxis, positive}, outputAxis);
          EXPECT_NEAR(
              RunLogicalGateContract(scheme, operation, {inputAxis, positive}, outputAxis),
              expected,
              ROUNDING_TOLERANCE);
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Runs the contract for Steane, FourTwoTwo, Clifford Noise Reduction (CliNR), both repetition axes and the
///        rotated surface code.
////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    AllEncodings,
    EncodingCliffordContract,
    ::testing::Values(
        "SteaneCode(1|3)",
        "FourTwoTwoCode(1)",
        "CliNR(2|1)",
        "RepetitionCode(Z|3)",
        "RepetitionCode(X|3)",
        "RotatedSurfaceCode(3)"));

////////////////////////////////////////////////////////////
/// @brief Fast signed phase/deformation checks before the exhaustive vocabulary sweep.
///
/// Tests complete preparation, physical surgery execution and byproduct-corrected
/// observation. Both signed input eigenstates distinguish S from its inverse.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceSurgerySignedReadout) {
  for (const std::string operation : {"H", "S", "St", "SqrtX"}) {
    for (const bool positive : {false, true}) {
      SCOPED_TRACE(operation + (positive ? "+" : "-"));
      const char input = ((operation == "SqrtX") ? 'Z' : 'X');
      const char output = ((operation == "H") ? 'Z' : 'Y');
      EXPECT_NEAR(
          RunLogicalGateContract("RotatedSurfaceCode(3)", operation, {input, positive}, output),
          RunLogicalGateContract("None", operation, {input, positive}, output),
          ROUNDING_TOLERANCE);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Surgery preparation and destructive readout share the simulation/replay byproduct path.
///
/// Zero-strength physical noise isolates encoding correctness while retaining
/// the noisy initialization/readout layouts. Y preparation and Y readout run
/// through physical surgery, and every attempt is accepted.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceSurgeryNoisyPreparationAndReadout) {
  for (const bool prepare : {false, true}) {
    for (const bool readout : {false, true}) {
      for (const bool positive : {false, true}) {
        for (const std::string operation : {"S", "H", "I"}) {
          const char input = ((operation == "S") ? 'X' : 'Y');
          SCOPED_TRACE(std::to_string(prepare) + std::to_string(readout) + operation + (positive ? "+" : "-"));
          CircuitLayout layout{{{operation, {{0}}}}};
          if (prepare) {
            layout.insert(layout.begin(), InstructionCycle{{std::string(positive ? "R" : "R_") + input, {{0}}}});
          }
          if (readout) {
            layout.push_back({{"MY", {{0}}}});
          }
          const PauliEigenstate initial{{{0}, {input, positive}}};
          const PauliOperator observable{false, {{{0}, 'Y'}}};
          const std::string id = "SurfaceNoisyBoundaryContract";
          Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
          noise.localization().UpdateNoiseParameter(0.0, 0);
          Encoding encoding("RotatedSurfaceCode(3)");
          encoding().Initialize(
              {{id, layout}}, {{initial, {{observable, id}}}}, noise, prepare, readout, "StabilizerState");
          noise.localization().Initialize(encoding, noise);
          noise.localization().ConstructNoiseMap(encoding, noise);
          Decoding decoding({"MWPM"});
          for (int repetition = 0; repetition < 3; ++repetition) {
            const auto results = encoding().Run(noise, decoding);
            EXPECT_NEAR(
                results.acceptedTrials.at("MWPM").at(id).at(0).trialExpectation,
                ((operation == "H") ? !positive : positive) ? 1.0 : 0.0,
                ROUNDING_TOLERANCE);
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Decoder calibration removes random surgery byproducts without losing joint logical signs.
///
/// Literal empty-fault extraction must yield no detectors and even logical
/// parity for a deterministic output. A Bell YY check distinguishes its negative
/// joint sign from its individually random marginals. No cache is read or written.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceSurgeryFaultCalibration) {
  for (const std::string gate : {"H", "S", "St", "Bell"}) {
    SCOPED_TRACE(gate);
    const bool bell = (gate == "Bell");
    CircuitLayout circuit =
        (bell ? CircuitLayout{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}} : CircuitLayout{{{gate, {{0}}}}});
    PauliEigenstate initialization{{{0}, {bell ? 'Z' : 'X', true}}};
    PauliOperator observable{false, {{{0}, (gate == "H") ? 'Z' : 'Y'}}};
    if (bell) {
      initialization[{1}] = {'Z', true};
      observable.second[{1}] = 'Y';
    }
    Noise noise("Depolarizing[CodeCapacity]", {1e-3, 1e-3, 1});
    noise.localization().UpdateNoiseParameter(1e-3, 0);
    Encoding encoding("RotatedSurfaceCode(3)");
    encoding().Initialize(
        {{gate, circuit}}, {{initialization, {{observable, gate}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    auto& surface = dynamic_cast<RotatedSurfaceCode&>(encoding());
    const auto outcomes = surface.ComputeFaultConfigurationOutcomes({}, noise, initialization, observable);
    ASSERT_FALSE(outcomes.empty());
    double total = 0;
    for (const auto& outcome : outcomes) {
      EXPECT_TRUE(outcome.detectors.empty());
      bool parity = false;
      for (const auto& [qubit, letters] : outcome.observables) {
        if (observable.second.contains(qubit)) {
          for (const auto letter : letters) {
            parity ^= (letter != observable.second.at(qubit));
          }
        }
      }
      EXPECT_FALSE(parity);
      total += outcome.probability;
    }
    EXPECT_NEAR(total, 1.0, ROUNDING_TOLERANCE);
  }
}

////////////////////////////////////////////////////////////
/// @brief Physical fault calibration agrees with replay on sparse surgery locations.
///
/// Early, middle and late literal Pauli faults exercise deformation, parity
/// measurement and return stages. This compares the actual detector records and
/// logical parity; it does not train a decoder on an incomplete fault inventory.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceSurgerySparseFaultReplay) {
  for (const std::string gate : {"H", "S"}) {
    SCOPED_TRACE(gate);
    const PauliEigenstate initial{{{0}, {'X', true}}};
    const PauliOperator observable{false, {{{0}, (gate == "H") ? 'Z' : 'Y'}}};
    Noise noise("Depolarizing[CircuitLevel(0)]", {1e-3, 1e-3, 1});
    noise.localization().UpdateNoiseParameter(1e-3, 0);
    Encoding encoding("RotatedSurfaceCode(3)");
    encoding().Initialize(
        {{gate, {{{gate, {{0}}}}}}}, {{initial, {{observable, gate}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    auto& surface = dynamic_cast<RotatedSurfaceCode&>(encoding());
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    ASSERT_GE(schedule.size(), 3U);
    std::vector<FaultEvent> events;
    std::vector<SampledFaultConfiguration> configurations;
    for (const auto index : {std::size_t{0}, schedule.size() / 2, schedule.size() - 1}) {
      const auto& location = schedule[index].first;
      const std::string label(location.qubits.size(), 'X');
      SampledFaultConfiguration faults;
      auto& cycle = faults[location.cycleIndex];
      auto& slot =
          ((noise.localization().GetEncodedLocalizedNoisePlacement(index) == NoisePlacement::BEFORE) ? cycle.first
                                                                                                     : cycle.second);
      slot.first.push_back(index);
      slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at(label));
      events.push_back(
          {label, location, surface.ComputeFaultConfigurationOutcomes(faults, noise, initial, observable)});
      configurations.push_back(std::move(faults));
      ASSERT_EQ(events.back().outcomes.size(), 1U) << "Pauli faults must have branch-independent corrected parity";
    }
    Decoding matching({"MWPM"});
    for (std::size_t index = 0; index < events.size(); ++index) {
      const auto& outcome = events[index].outcomes.front();
      for (const auto seed : {17, 31}) {
        const auto trace =
            surface.TraceFaultConfiguration(gate, configurations[index], noise, matching, "StabilizerState", seed);
        ASSERT_TRUE(trace.accepted);
        const auto& diagnostic = trace.decoders.at("MWPM");
        std::set<std::string> observed;
        std::set<std::string> calibrated;
        for (const auto row : diagnostic.flips) {
          const auto& detector = diagnostic.detectors.at(row);
          observed.insert(FaultOutcomeDetectorKey(detector));
          for (const auto& [site, cycles] : detector) {
            for (const auto cycle : cycles) {
              EXPECT_LE(cycle, trace.execution.endCycle) << "Detector coordinates must be finite physical cycles";
            }
          }
        }
        for (const auto& detector : outcome.detectors) {
          calibrated.insert(FaultOutcomeDetectorKey(detector));
        }
        EXPECT_EQ(observed, calibrated);
        for (const auto& cycle : diagnostic.executionCycles) {
          ASSERT_TRUE(cycle.has_value());
          EXPECT_GE(*cycle, trace.execution.firstCycle);
          EXPECT_LE(*cycle, trace.execution.endCycle);
        }
        bool logicalFlip = false;
        if (outcome.observables.contains({0})) {
          for (const auto letter : outcome.observables.at({0})) {
            logicalFlip ^= (letter != observable.second.at({0}));
          }
        }
        bool decoderFlip = false;
        if (diagnostic.predictedFlips.contains({0})) {
          for (const auto letter : diagnostic.predictedFlips.at({0})) {
            decoderFlip ^= (letter != 'I' && letter != observable.second.at({0}));
          }
        }
        const double corrected = trace.expectations.at("MWPM");
        const double raw = (decoderFlip ? 1.0 - corrected : corrected);
        EXPECT_DOUBLE_EQ(raw, logicalFlip ? 0.0 : 1.0);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks calibration, replay and matching for a complete single-qubit stabilizer-fault model.
///
/// Every positive physical outcome branch is decoded. Uncorrected outcomes are recovered from the MWPM trace by
/// undoing its predicted logical flips. Direct replay covers every
/// site when @p replayEverySite is set, otherwise the first, middle and last site of
/// each arity. Random reset/Clifford branches need not fire detectors; their joint
/// detector/logical signature must instead belong to the calibrated distribution.
///
/// @param encoding Initialized distance-three surgery encoding.
/// @param noise Localized full-support single-qubit Clifford/reset mixture.
/// @param id Circuit/readout context identifier.
/// @param initial Logical product-state preparation.
/// @param observable Signed deterministic output projector.
/// @param replayEverySite Whether direct replay visits every localized site.
/// @param checkMatching Whether to build the full graph and replay zero-fault and single-fault traces through it;
///        when false, only the calibrated zero-fault outcome is checked.
////////////////////////////////////////////////////////////
static void CheckSurfaceSurgeryStabilizerFaults(
    Encoding& encoding,
    Noise& noise,
    const std::string& id,
    const PauliEigenstate& initial,
    const PauliOperator& observable,
    bool replayEverySite,
    bool checkMatching = true) {
  auto& surface = dynamic_cast<RotatedSurfaceCode&>(encoding());
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_FALSE(schedule.empty());
  const auto DetectorKeys = [](const std::vector<Detector>& detectors) {
    std::set<std::string> keys;
    for (const auto& detector : detectors) {
      keys.insert(FaultOutcomeDetectorKey(detector));
    }
    return keys;
  };
  const auto LogicalFlip = [&](const auto& flips) {
    bool parity = false;
    for (const auto& [qubit, letters] : flips) {
      if (observable.second.contains(qubit)) {
        for (const auto letter : letters) {
          parity ^= (letter != 'I' && letter != observable.second.at(qubit));
        }
      }
    }
    return parity;
  };
  const auto emptyOutcomes = surface.ComputeFaultConfigurationOutcomes({}, noise, initial, observable);
  ASSERT_FALSE(emptyOutcomes.empty());
  double emptyMass = 0.0;
  for (const auto& outcome : emptyOutcomes) {
    ASSERT_TRUE(outcome.detectors.empty());
    ASSERT_FALSE(LogicalFlip(outcome.observables));
    emptyMass += outcome.probability;
  }
  EXPECT_NEAR(emptyMass, 1.0, ROUNDING_TOLERANCE);
  if (!checkMatching) {
    return;
  }

  // Build from the complete localized model, never from only the replay probes.
  std::cout << "Building stabilizer surgery graph " << id << ": " << schedule.size() << " sites" << std::endl;
  Decoding matching({"MWPM"});
  ASSERT_NO_THROW(matching.Initialize(encoding, noise, id));
  EXPECT_TRUE(matching.Decode({}).at("MWPM").empty());
  for (std::uint64_t seed = 0; seed < 16; ++seed) {
    const auto trace = surface.TraceFaultConfiguration(id, {}, noise, matching, "StabilizerState", seed);
    ASSERT_TRUE(trace.accepted);
    ASSERT_TRUE(trace.decoders.at("MWPM").flips.empty()) << "seed=" << seed;
    ASSERT_DOUBLE_EQ(trace.expectations.at("MWPM"), 1.0) << "seed=" << seed;
  }
  const auto& events = surface.GetFaultOutcomes(noise, id);
  ASSERT_FALSE(events.empty());
  std::map<std::size_t, std::vector<std::size_t>> sitesByArity;
  for (std::size_t site = 0; site < schedule.size(); ++site) {
    sitesByArity[schedule[site].first.qubits.size()].push_back(site);
  }
  std::set<std::size_t> replaySites;
  for (const auto& [arity, sites] : sitesByArity) {
    EXPECT_TRUE(arity == 1 || arity == 2);
    if (replayEverySite) {
      replaySites.insert(sites.begin(), sites.end());
    } else {
      for (const auto index : {std::size_t{0}, sites.size() / 2, sites.size() - 1}) {
        replaySites.insert(sites[index]);
      }
    }
  }
  std::unordered_map<CircuitLocation, std::size_t> siteIndices;
  for (std::size_t site = 0; site < schedule.size(); ++site) {
    ASSERT_TRUE(siteIndices.emplace(schedule[site].first, site).second);
  }
  std::map<std::set<std::string>, bool> decodedParities;
  std::map<std::size_t, std::set<std::string>> checkedLabels;
  std::size_t branches = 0;
  std::size_t detected = 0;
  std::size_t replayed = 0;
  for (const auto& event : events) {
    if (event.synthetic) {
      continue;
    }
    const auto site = siteIndices.at(event.circuitLocation);
    SCOPED_TRACE(id + " site=" + std::to_string(site) + " fault=" + event.faultOperationType);
    checkedLabels[site].insert(event.faultOperationType);
    double mass = 0.0;
    for (const auto& outcome : event.outcomes) {
      ASSERT_GT(outcome.probability, 0.0);
      mass += outcome.probability;
      const auto keys = DetectorKeys(outcome.detectors);
      auto [prediction, inserted] = decodedParities.try_emplace(keys);
      if (inserted) {
        prediction->second = LogicalFlip(matching.Decode(outcome.detectors).at("MWPM"));
      }
      ASSERT_EQ(prediction->second, LogicalFlip(outcome.observables)) << "branch=" << outcome.branchId;
      ++branches;
      detected += !keys.empty();
    }
    EXPECT_NEAR(mass, 1.0, ROUNDING_TOLERANCE);
    if (!replaySites.contains(site)) {
      continue;
    }
    SampledFaultConfiguration faults;
    auto& cycle = faults[event.circuitLocation.cycleIndex];
    auto& slot =
        ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE) ? cycle.first
                                                                                                  : cycle.second);
    slot.first.push_back(site);
    slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at(event.faultOperationType));
    for (const std::uint64_t seed : {17, 31, 53, 97}) {
      const auto trace = surface.TraceFaultConfiguration(id, faults, noise, matching, "StabilizerState", seed);
      ASSERT_TRUE(trace.accepted);
      const auto& diagnostic = trace.decoders.at("MWPM");
      std::vector<Detector> detectors;
      for (const auto row : diagnostic.flips) {
        detectors.push_back(diagnostic.detectors.at(row));
      }
      const auto keys = DetectorKeys(detectors);
      const double corrected = trace.expectations.at("MWPM");
      const double raw = (LogicalFlip(diagnostic.predictedFlips) ? 1.0 - corrected : corrected);
      EXPECT_TRUE(
          std::any_of(
              event.outcomes.begin(),
              event.outcomes.end(),
              [&](const auto& outcome) {
                return DetectorKeys(outcome.detectors) == keys && raw == (LogicalFlip(outcome.observables) ? 0.0 : 1.0);
              }))
          << "Replay detector/logical signature absent from calibration; seed=" << seed;
      const bool correction = LogicalFlip(matching.Decode(detectors).at("MWPM"));
      EXPECT_DOUBLE_EQ(correction ? 1.0 - raw : raw, 1.0);
      ++replayed;
    }
  }
  ASSERT_EQ(checkedLabels.size(), schedule.size());
  for (const auto& [site, labels] : checkedLabels) {
    EXPECT_EQ(labels.size(), 29U * schedule[site].first.qubits.size()) << "site=" << site;
  }
  EXPECT_GT(branches, 0U);
  EXPECT_GT(detected, 0U);
  EXPECT_GT(replayed, 0U);
  std::cout << "Stabilizer surgery coverage " << id << ": " << schedule.size() << " sites, " << branches
            << " positive branches, " << replayed << " replay shots\n";
}

////////////////////////////////////////////////////////////
/// @brief H/S matching corrects all 23 nonidentity Cliffords and six signed resets at input sites.
///
/// Code-capacity localization makes exhaustive per-site replay inexpensive.
/// The opt-in circuit-level Bell test below covers interior surgery faults.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceSurgeryMatchingRecovery) {
  for (const std::string gate : {"H", "S"}) {
    SCOPED_TRACE(gate);
    const PauliEigenstate initial{{{0}, {'X', true}}};
    const PauliOperator observable{false, {{{0}, (gate == "H") ? 'Z' : 'Y'}}};
    Noise noise("StochasticStabilizer(29|0|1|1|0)[CodeCapacity]", {1e-3, 1e-3, 1});
    noise.localization().UpdateNoiseParameter(1e-3, 0);
    Encoding encoding("RotatedSurfaceCode(3)");
    encoding().Initialize(
        {{gate, {{{gate, {{0}}}}}}}, {{initial, {{observable, gate}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
    ASSERT_FALSE(schedule.empty());
    std::set<QubitCoordinates> expected;
    std::set<QubitCoordinates> actual;
    for (std::uint16_t x = 9; x <= 13; x += 2) {
      for (std::uint16_t y = 9; y <= 13; y += 2) {
        expected.insert({x, y});  // Every real input site, including data measured later.
      }
    }
    // H also prepares two extension data sites in cycle zero that are never
    // measured. Like noisy logical preparation, these are not readout ancillas.
    if (gate == "H") {
      expected.insert({9, 7});
      expected.insert({13, 7});
    }
    for (const auto& [location, channel] : schedule) {
      EXPECT_EQ(location.cycleIndex, 0U);
      ASSERT_EQ(location.qubits.size(), 1U);
      EXPECT_TRUE(actual.insert(location.qubits.front()).second);
    }
    EXPECT_EQ(actual, expected);
    CheckSurfaceSurgeryStabilizerFaults(encoding, noise, gate, initial, observable, true);
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks fault-free seeded two-qubit brickwork in both independent output bases.
///
/// Uses the production brickwork pattern (random single-qubit layer, CNOT, random single-qubit layer)
/// with a local seeded generator, so no persistent random-circuit cache is used.
/// Both independent output stabilizers are checked without building the exhaustive
/// fault graph. The opt-in Bell test below supplies circuit-level matching.
////////////////////////////////////////////////////////////
static void CheckSurfaceBrickworkNoFaultModel() {
  std::vector<std::string> labels(SQ_CLIFFORD_OPERATIONS.begin(), SQ_CLIFFORD_OPERATIONS.end());
  std::sort(labels.begin(), labels.end());
  std::mt19937 rng(731);
  CircuitLayout circuit(3);
  for (const std::size_t layer : {0U, 2U}) {
    for (std::uint16_t qubit = 0; qubit < 2; ++qubit) {
      circuit[layer][labels[rng() % labels.size()]].push_back({qubit});
    }
  }
  circuit[1]["CNOT"] = {{0}, {1}};
  for (std::size_t layer = 0; layer < circuit.size(); ++layer) {
    for (const auto& [operation, qubits] : circuit[layer]) {
      std::cout << "Brickwork layer " << layer << ": " << operation;
      for (const auto& qubit : qubits) {
        std::cout << ' ' << qubit.front();
      }
      std::cout << '\n';
    }
  }
  const PauliEigenstate initial{{{0}, {'Z', true}}, {{1}, {'Z', true}}};
  const auto observables =
      StabilizerState::ConjugatePauliOperators({{false, {{{0}, 'Z'}}}, {false, {{{1}, 'Z'}}}}, circuit);
  ASSERT_EQ(observables.size(), 2U);
  for (std::size_t probe = 0; probe < observables.size(); ++probe) {
    const std::string id = "SurgeryBrickwork2Depth3Seed731Probe" + std::to_string(probe);
    SCOPED_TRACE(id);
    Noise noise("StochasticStabilizer(29|0|1|1|0)[CircuitLevel(0)]", {1e-3, 1e-3, 1});
    noise.localization().UpdateNoiseParameter(1e-3, 0);
    Encoding encoding("RotatedSurfaceCode(3)");
    encoding().Initialize(
        {{id, circuit}}, {{initial, {{observables[probe], id}}}}, noise, false, false, "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    noise.localization().ConstructNoiseMap(encoding, noise);
    ASSERT_NO_FATAL_FAILURE(
        CheckSurfaceSurgeryStabilizerFaults(encoding, noise, id, initial, observables[probe], false, false));
  }
}

////////////////////////////////////////////////////////////
/// @brief Fault-free random brickwork has no detector flips across surgery branches and both output generators.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceBrickworkNoFaultDetectors) {
  CheckSurfaceBrickworkNoFaultModel();
}

////////////////////////////////////////////////////////////
/// @brief Checks distance-three Bell preparation from |00> with logical ZZ readout.
///
/// The logical body is H(0), CNOT(0,1), with ideal preparation/readout and
/// circuit-level single-qubit Clifford/reset faults, including idle locations.
/// ZZ checks only Bell parity. The separate
/// random-brickwork zero-fault test still checks both output generators.
///
/// @param checkMatching Whether to calibrate all literal single faults and verify MWPM recovery.
/// @param codeCapacity Whether to use the smaller input-fault model and repeat recovery with a warm cache.
////////////////////////////////////////////////////////////
static void CheckSurfaceBellFaultModel(bool checkMatching, bool codeCapacity = false) {
  const std::string id = "SurgeryBellZZ";
  const CircuitLayout circuit{{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}};
  const PauliEigenstate initial{{{0}, {'Z', true}}, {{1}, {'Z', true}}};
  const PauliOperator observable{false, {{{0}, 'Z'}, {{1}, 'Z'}}};
  Noise noise(
      std::string("StochasticStabilizer(29|0|1|1|0)[") + (codeCapacity ? "CodeCapacity]" : "CircuitLevel(0)]"),
      {1e-3, 1e-3, 1});
  noise.localization().UpdateNoiseParameter(1e-3, 0);
  Encoding encoding("RotatedSurfaceCode(3)");
  encoding().Initialize({{id, circuit}}, {{initial, {{observable, id}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
  ASSERT_NO_FATAL_FAILURE(
      CheckSurfaceSurgeryStabilizerFaults(encoding, noise, id, initial, observable, false, checkMatching));
  if (codeCapacity && checkMatching) {
    ASSERT_NO_FATAL_FAILURE(CheckSurfaceSurgeryStabilizerFaults(encoding, noise, id, initial, observable, false, true));
  }
}

////////////////////////////////////////////////////////////
/// @brief Bell preparation has no fault-free detector flips and preserves logical ZZ parity.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceBellNoFaultDetectors) {
  CheckSurfaceBellFaultModel(false);
}

////////////////////////////////////////////////////////////
/// @brief Explicit Bell ZZ recovery agrees with physical replay and a reloaded matching topology.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceBellJointParityWarmRecovery) {
  CheckSurfaceBellFaultModel(true, true);
}

////////////////////////////////////////////////////////////
/// @class SurfaceCalibrationOracle
/// @brief Lets a test switch a surface code between symbolic and conditioned-branch fault calibration.
////////////////////////////////////////////////////////////
class SurfaceCalibrationOracle : public RotatedSurfaceCode {
  public:
    // Inherited constructors; their contracts are documented in RotatedSurfaceCode.
    using RotatedSurfaceCode::RotatedSurfaceCode;

    ////////////////////////////////////////////////////////////
    /// @brief Whether calibration uses the symbolic path; false selects the conditioned-branch oracle.
    ////////////////////////////////////////////////////////////
    bool symbolic = true;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Reports the calibration path selected by symbolic.
    ///
    /// @return True for symbolic calibration.
    ////////////////////////////////////////////////////////////
    bool UsesSymbolicFaultCalibration() const override {
      return symbolic;
    }
};

////////////////////////////////////////////////////////////
/// @brief Joint detector/logical distributions agree for all single-qubit Clifford/reset labels.
///
/// Compares probabilities across representations; branch identifiers (IDs) are representation-local.
/// Idle memory, H and S cover both detector models and distinct logical readout bases.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, SurfaceSymbolicCalibrationMatchesConditionedBranches) {
  const auto Distribution = [](const std::vector<FaultOutcome>& outcomes) {
    std::map<std::pair<std::set<std::string>, std::map<QubitCoordinates, std::vector<char>>>, double> result;
    for (const auto& outcome : outcomes) {
      std::set<std::string> detectors;
      for (const auto& detector : outcome.detectors) {
        detectors.insert(FaultOutcomeDetectorKey(detector));
      }
      std::map<QubitCoordinates, std::vector<char>> observables(outcome.observables.begin(), outcome.observables.end());
      for (auto& [q, letters] : observables) {
        std::sort(letters.begin(), letters.end());
      }
      result[{detectors, observables}] += outcome.probability;
    }
    return result;
  };
  for (const std::string gate : {"I", "H", "S"}) {
    for (const bool noisyEnds : {false, true}) {
      SCOPED_TRACE(gate + (noisyEnds ? " noisy negative preparation/readout" : " ideal preparation/readout"));
      const PauliEigenstate initial{{{0}, {'X', !noisyEnds}}};
      const PauliOperator observable{false, {{{0}, (gate == "H") ? 'Z' : (gate == "S") ? 'Y' : 'X'}}};
      Noise noise("StochasticStabilizer(29|0|1|1|0)[CodeCapacity]", {1e-3, 1e-3, 1});
      noise.localization().UpdateNoiseParameter(1e-3, 0);
      Encoding encoding("RotatedSurfaceCode(3)");
      CircuitLayout circuit{{{gate, {{0}}}}};
      if (noisyEnds) {
        circuit.insert(circuit.begin(), {{"R_X", {{0}}}});
        circuit.push_back({{"M" + std::string(1, observable.second.at({0})), {{0}}}});
      }
      ASSERT_NO_THROW(
          encoding().Initialize(
              {{gate, circuit}}, {{initial, {{observable, gate}}}}, noise, noisyEnds, noisyEnds, "StabilizerState"));
      noise.localization().Initialize(encoding, noise);
      noise.localization().ConstructNoiseMap(encoding, noise);
      SurfaceCalibrationOracle oracle("3");
      static_cast<RotatedSurfaceCode&>(oracle) = dynamic_cast<RotatedSurfaceCode&>(encoding());
      const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
      ASSERT_GE(schedule.size(), 3U);
      const auto Compare = [&](const SampledFaultConfiguration& faults) {
        oracle.symbolic = false;
        std::vector<FaultOutcome> expected;
        std::vector<FaultOutcome> actual;
        ASSERT_NO_THROW(expected = oracle.ComputeFaultConfigurationOutcomes(faults, noise, initial, observable));
        oracle.symbolic = true;
        ASSERT_NO_THROW(actual = oracle.ComputeFaultConfigurationOutcomes(faults, noise, initial, observable));
        EXPECT_EQ(Distribution(actual), Distribution(expected));
      };
      Compare({});
      for (const auto site : {std::size_t{0}, schedule.size() / 2, schedule.size() - 1}) {
        const auto& [location, channel] = schedule[site];
        for (const auto& label : FaultOutcomeOperationLabels(noise, location, channel, 1.0, 1e-3)) {
          SCOPED_TRACE(gate + " site=" + std::to_string(site) + " label=" + label);
          SampledFaultConfiguration faults;
          auto& cycle = faults[location.cycleIndex];
          auto& slot =
              ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE) ? cycle.first
                                                                                                        : cycle.second);
          slot.first.push_back(site);
          slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at(label));
          Compare(faults);
        }
      }
      // Literal multi-fault configurations can change the measurement rank, so they are evolved jointly.
      SampledFaultConfiguration joint;
      for (std::size_t i = 0; i < 3; ++i) {
        const auto site = ((i == 0) ? 0 : (i == 1) ? schedule.size() / 2 : schedule.size() - 1);
        auto& cycle = joint[schedule[site].first.cycleIndex];
        auto& slot =
            ((noise.localization().GetEncodedLocalizedNoisePlacement(site) == NoisePlacement::BEFORE) ? cycle.first
                                                                                                      : cycle.second);
        slot.first.push_back(site);
        slot.second.push_back(GetSerializedFaultOperationLabelIndexMap().at(std::array{"H", "RX", "WZ"}[i]));
      }
      Compare(joint);
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Opt-in exhaustive circuit-level Clifford/reset matching validation for Bell ZZ preparation.
///
/// Tests all 29 nonidentity single-qubit Clifford/reset labels at every localized
/// location of H(0), CNOT(0,1). All positive calibrated branches must be corrected
/// for logical ZZ; physical replay also probes early/middle/late locations.
/// Enable with --gtest_also_run_disabled_tests and this test's exact filter.
/// Successful zero-fault checks alone do not validate the matching graph.
////////////////////////////////////////////////////////////
TEST(EncodingCliffordContractSmoke, DISABLED_SurfaceBellStabilizerFaultMatching) {
  CheckSurfaceBellFaultModel(true);
}

////////////////////////////////////////////////////////////
/// @brief Executes a two-block gate, optionally after changing the control frame.
///
/// @param scheme Concrete encoding identifier.
/// @param operation Two-qubit Clifford gate label.
/// @param controlHadamard Whether a logical H precedes the gate on qubit zero.
/// @param input Product-state preparation axes for logical qubits zero and one.
/// @param output Pauli readout axes, with I omitting a logical qubit.
/// @return Accepted projector expectation from the code's decoder (MWPM for the surface code, Native otherwise).
/// @throws std::runtime_error If the decoder has no accepted trial for the circuit.
////////////////////////////////////////////////////////////
static double RunTwoBlockGateContract(
    const std::string& scheme,
    const std::string& operation,
    const bool controlHadamard,
    const std::string& input,
    const std::string& output) {
  const std::string id = "TwoBlockContract_" + operation + (controlHadamard ? "_H0" : "");
  CircuitLayout circuit;
  if (controlHadamard) {
    circuit.push_back({{"H", {{0}}}});
  }
  circuit.push_back({{operation, {{0}, {1}}}});
  const PauliEigenstate initialization{{{0}, {input[0], true}}, {{1}, {input[1], true}}};
  PauliOperator observable{false, {}};
  if (output[0] != 'I') {
    observable.second[{0}] = output[0];
  }
  if (output[1] != 'I') {
    observable.second[{1}] = output[1];
  }
  Noise noise("Depolarizing[CodeCapacity]", {0.0, 0.0, 1});
  noise.localization().UpdateNoiseParameter(0.0, 0);
  Encoding encoding(scheme);
  encoding().Initialize(
      {{id, circuit}}, {{initialization, {{observable, id}}}}, noise, false, false, "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  noise.localization().ConstructNoiseMap(encoding, noise);
  const std::string decoderName = (scheme.starts_with("RotatedSurfaceCode") ? "MWPM" : NATIVE_DECODER_IDENTIFIER);
  Decoding decoding({decoderName});
  const auto results = encoding().Run(noise, decoding);
  const auto accepted = results.acceptedTrials.find(decoderName);
  if (accepted == results.acceptedTrials.end() || !accepted->second.contains(id)) {
    throw std::runtime_error("Noiseless two-block attempt was rejected");
  }
  return accepted->second.at(id).at(0).trialExpectation;
}

////////////////////////////////////////////////////////////
/// @brief Checks two-block gates with directional, phase and mixed-frame inputs.
///
/// Single-qubit and joint observables prevent a correct marginal from hiding a
/// wrong entangling operation. Explicitly unsupported repetition gates remain
/// separate from accepted operations that implement the wrong logical map.
////////////////////////////////////////////////////////////
TEST_P(EncodingCliffordContract, TwoBlockVocabularyMatchesUnencodedAction) {
  const std::string scheme = GetParam();
  for (const std::string operation : {"CNOT", "CX", "CY", "CZ", "XCY", "SWAP", "H0_CNOT"}) {
    const bool controlHadamard = (operation == "H0_CNOT");
    const std::string gate = (controlHadamard ? "CNOT" : operation);
    if (scheme.starts_with("RepetitionCode") && (controlHadamard || gate == "CY" || gate == "XCY")) {
      EXPECT_THROW(RunTwoBlockGateContract(scheme, gate, controlHadamard, "XZ", "XX"), std::invalid_argument);
      continue;
    }
    for (const std::string input : {"XZ", "ZX", "YY"}) {
      for (const std::string output :
           {"XI", "YI", "ZI", "IX", "IY", "IZ", "XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"}) {
        SCOPED_TRACE(scheme + " " + operation + " input=" + input + " output=" + output);
        const double expected = RunTwoBlockGateContract("None", gate, controlHadamard, input, output);
        EXPECT_NEAR(
            RunTwoBlockGateContract(scheme, gate, controlHadamard, input, output), expected, ROUNDING_TOLERANCE);
      }
    }
  }
}
