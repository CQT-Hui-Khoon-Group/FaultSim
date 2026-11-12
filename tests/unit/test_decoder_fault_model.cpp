////////////////////////////////////////////////////////////
/// @file test_decoder_fault_model.cpp
/// @brief Equivalence and integration tests for the uniform minimum-weight perfect matching (MWPM) fault models.
///
/// Compares the full stabilizer-channel catalogue with its compact reduction, then checks joint
/// detector/logical distributions and graphs using entangled calibration probes.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Circuit/Memory.hpp>
#include <Simulation/Decoding/DecoderFaultModel.hpp>
#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Encoding/ErrorCorrectionCodeBase.hpp>
#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Serialization.hpp>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <gtest/gtest.h>
#include <test_paths.hpp>

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for values that differ from their expected value only by double-precision rounding.
////////////////////////////////////////////////////////////
constexpr double ROUNDING_TOLERANCE = 1e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for a probability mass that sums to one up to rounding.
////////////////////////////////////////////////////////////
constexpr double MASS_ROUNDING_TOLERANCE = 2e-14;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance between quantities built from the full and from the compact uniform endpoint.
////////////////////////////////////////////////////////////
constexpr double COMPACT_ENDPOINT_TOLERANCE = 2e-12;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance between circuit fault-outcome probabilities from the full and from the compact fault list.
////////////////////////////////////////////////////////////
constexpr double COMPACT_OUTCOME_TOLERANCE = 2e-11;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance for mixture parameters and infidelities recovered by inverting the uniform mixture.
////////////////////////////////////////////////////////////
constexpr double MIXTURE_PARAMETER_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Absolute tolerance between matching-edge weights from fault lists that differ only by rounding.
////////////////////////////////////////////////////////////
constexpr double EDGE_WEIGHT_TOLERANCE = 1e-9;

////////////////////////////////////////////////////////////
/// @brief Projector-branch probability below which a calibration outcome is dropped.
////////////////////////////////////////////////////////////
constexpr double BRANCH_PROBABILITY_CUTOFF = 1e-14;

////////////////////////////////////////////////////////////
/// @brief Smallest norm counted as a real difference between two-qubit general and Pauli uniform mixtures.
////////////////////////////////////////////////////////////
constexpr double DISTINCT_PTM_THRESHOLD = 1e-6;

////////////////////////////////////////////////////////////
/// @brief Smallest norm counted as a nonzero nonunital column of the two-qubit compact uniform transfer matrix.
////////////////////////////////////////////////////////////
constexpr double NONUNITAL_COLUMN_THRESHOLD = 1e-5;

////////////////////////////////////////////////////////////
/// @brief Builds the literal endpoint channel from operation priors.
///
/// @param mode Uniform policy.
/// @param arity Qubit count.
/// @param full Whether to use the complete catalogue oracle.
/// @return Endpoint Pauli transfer matrix (PTM).
////////////////////////////////////////////////////////////
static Eigen::MatrixXd UniformTestPtm(DecoderFaultModelMode mode, int arity, bool full) {
  const int dimension = 1 << (2 * arity);
  Eigen::MatrixXd result = Eigen::MatrixXd::Zero(dimension, dimension);
  const auto& matrices = GetStabilizerChannelPTMs(arity);
  for (const auto& [label, probability] : DecoderUniformEndpoint(mode, arity, full)) {
    result += probability * matrices.at(label);
  }
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Reduction keeps each reset probability and the full catalogue's endpoint channel, and the mixture parameter
/// inverts both configured metrics.
////////////////////////////////////////////////////////////
TEST(DecoderFaultModel, CatalogueReductionAndMetrics) {
  for (int arity : {1, 2}) {
    const int dimension = 1 << arity;
    const int count = ((arity == 1) ? 29 : 11549);
    const auto full = DecoderUniformEndpoint(DecoderFaultModelMode::UNIFORM_GENERAL, arity, true);
    const auto compact = DecoderUniformEndpoint(DecoderFaultModelMode::UNIFORM_GENERAL, arity);
    ASSERT_EQ(full.size(), count + 1);
    ASSERT_EQ(compact.size(), (arity == 1) ? 10 : 46);
    for (const auto& [label, probability] : compact) {
      if (label.starts_with("R")) {
        EXPECT_DOUBLE_EQ(probability, full.at(label));
      }
    }
    const auto original = UniformTestPtm(DecoderFaultModelMode::UNIFORM_GENERAL, arity, true);
    const auto reduced = UniformTestPtm(DecoderFaultModelMode::UNIFORM_GENERAL, arity, false);
    EXPECT_LT((original - reduced).cwiseAbs().maxCoeff(), COMPACT_ENDPOINT_TOLERANCE);
    const auto pauli = UniformTestPtm(DecoderFaultModelMode::UNIFORM_PAULI, arity, false);
    const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(reduced.rows(), reduced.cols());
    const auto matchedGeneral =
        (identity +
         DecoderUniformMixtureParameter(DecoderFaultModelMode::UNIFORM_GENERAL, arity, .05, "ChannelInfidelity(AVG)") *
             (reduced - identity))
            .eval();
    const auto matchedPauli =
        (identity +
         DecoderUniformMixtureParameter(DecoderFaultModelMode::UNIFORM_PAULI, arity, .05, "ChannelInfidelity(AVG)") *
             (pauli - identity))
            .eval();
    if (arity == 1) {
      EXPECT_LT((matchedGeneral - matchedPauli).norm(), ROUNDING_TOLERANCE);
    } else {
      EXPECT_GT((matchedGeneral - matchedPauli).norm(), DISTINCT_PTM_THRESHOLD);
    }
    if (arity == 2) {
      EXPECT_GT(reduced.block(1, 0, 15, 1).norm(), NONUNITAL_COLUMN_THRESHOLD);
    }
    for (auto mode : {DecoderFaultModelMode::UNIFORM_GENERAL, DecoderFaultModelMode::UNIFORM_PAULI}) {
      const auto ptm = UniformTestPtm(mode, arity, false);
      for (const std::string metric : {"ChannelInfidelity(AVG)", "ChannelInfidelity(WRST)"}) {
        const double endpoint =
            (metric.ends_with("(AVG)") ? (dimension * dimension - ptm.trace()) / (dimension * (dimension + 1.0))
                                       : CalculateChannelInfidelity(ptm));
        for (double q : {0.0, 1e-12, 1e-6, .001, .05, .4, 1.0}) {
          EXPECT_NEAR(
              DecoderUniformMixtureParameter(mode, arity, q * endpoint, metric), q, MIXTURE_PARAMETER_TOLERANCE);
          const auto weights = DecoderUniformEndpoint(mode, arity);
          double mass = 1.0 - q;
          for (const auto& [label, weight] : weights) {
            EXPECT_GE(weight, 0.0);
            mass += q * weight;
          }
          EXPECT_NEAR(mass, 1.0, MASS_ROUNDING_TOLERANCE);
          if (q == .4) {
            const Eigen::MatrixXd mixture = (1.0 - q) * Eigen::MatrixXd::Identity(ptm.rows(), ptm.cols()) + q * ptm;
            if (metric.ends_with("(WRST)")) {
              EXPECT_NEAR(CalculateChannelInfidelity(mixture), q * endpoint, MIXTURE_PARAMETER_TOLERANCE);
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> spectrum(ConstructChoiFromPTM(mixture));
            EXPECT_GT(spectrum.eigenvalues().minCoeff(), -ROUNDING_TOLERANCE);
          }
        }
        EXPECT_THROW(DecoderUniformMixtureParameter(mode, arity, endpoint + .01, metric), std::invalid_argument);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Generates exact Bell-probe outcome probabilities from each literal channel's Choi matrix.
///
/// Each Pauli-labelled Bell outcome defines a joint detector/logical signature;
/// this exercises undetectable logical effects and correlated detector edges.
///
/// @param arity Noisy register size; the reference register stays ideal.
/// @param location Single localized site.
/// @param full Whether to enumerate the complete General catalogue.
/// @return Tagged conditional calibration.
////////////////////////////////////////////////////////////
static DecoderFaultCalibration BellProbeCalibration(int arity, const CircuitLocation& location, bool full) {
  DecoderFaultCalibration result{DecoderFaultModelMode::UNIFORM_GENERAL, {}, full};
  const auto paulis = GetOrderedPauliBasis(arity);
  const auto& matrices = GetStabilizerChannelPTMs(arity);
  std::vector<Eigen::MatrixXcd> projectors;
  for (const auto& [label, pauli] : paulis) {
    projectors.push_back(ConstructChoiFromPTM(ComputePauliTransferMatrix({pauli})));
  }
  for (const auto& [label, prior] : DecoderUniformEndpoint(result.mode, arity, full)) {
    FaultEvent event;
    event.circuitLocation = location;
    event.faultOperationType = label;
    const auto choi = ConstructChoiFromPTM(matrices.at(label));
    for (std::size_t index = 0; index < projectors.size(); ++index) {
      const double probability = (choi * projectors[index]).trace().real();
      if (probability < BRANCH_PROBABILITY_CUTOFF) {
        continue;
      }
      FaultOutcome outcome;
      outcome.probability = probability;
      outcome.branchId = index;
      // One bit is logical-only; the others are a jointly measured detector signature.
      if (index & 1) {
        outcome.observables[QubitCoordinates{0}] = {'X'};
      }
      for (int bit = 1; bit < 2 * arity; ++bit) {
        if (index & (1U << bit)) {
          outcome.detectors.push_back(Detector{{QubitCoordinates{static_cast<std::uint16_t>(bit)}, {0}}});
        }
      }
      event.outcomes.push_back(std::move(outcome));
    }
    result.events.push_back(std::move(event));
  }
  return result;
}

////////////////////////////////////////////////////////////
/// @brief Full and compact channels have identical canonical probabilities, graphs and decoding.
////////////////////////////////////////////////////////////
TEST(DecoderFaultModel, BellDetectorGraphEquivalence) {
  for (int arity : {1, 2}) {
    Encoding encoding("None");
    Noise noise(
        (arity == 1) ? "AmplitudeDamping[GateLevel]" : "AmplitudeDamping[GateLevel(1)]",
        {.001, .001, 1},
        "ChannelInfidelity(AVG)");
    const PauliEigenstate initialization{{{0}, {'Z', true}}, {{1}, {'Z', true}}};
    const CircuitLayout layout = ((arity == 1) ? CircuitLayout{{{"I", {{0}}}}} : CircuitLayout{{{"CNOT", {{0}, {1}}}}});
    encoding().Initialize(
        {{"probe", layout}},
        {{initialization, {{{false, {{{0}, 'Z'}}}, "probe"}}}},
        noise,
        false,
        false,
        "StabilizerState");
    noise.localization().Initialize(encoding, noise);
    ASSERT_EQ(noise.localization().GetEncodedLocalizedSchedule().size(), 1);
    noise.localization().UpdateNoiseParameter(.001, 0);
    const auto location = noise.localization().GetEncodedLocalizedSchedule().front().first;
    const auto full = BellProbeCalibration(arity, location, true);
    const auto compact = BellProbeCalibration(arity, location, false);
    const auto a = CanonicalizeDecoderFaults(full, noise);
    const auto b = CanonicalizeDecoderFaults(compact, noise);
    ASSERT_EQ(a.size(), b.size());
    ASSERT_EQ(a.front().outcomes.size(), b.front().outcomes.size());
    double mass = 0.0;
    for (std::size_t i = 0; i < a.front().outcomes.size(); ++i) {
      const auto& first = a.front().outcomes[i];
      const auto& second = b.front().outcomes[i];
      EXPECT_EQ(first.detectors, second.detectors);
      EXPECT_EQ(first.observables, second.observables);
      EXPECT_NEAR(first.probability, second.probability, COMPACT_ENDPOINT_TOLERANCE);
      mass += first.probability;
    }
    EXPECT_NEAR(mass, 1.0, COMPACT_ENDPOINT_TOLERANCE);
    MWPM original(full, noise);
    MWPM reduced(compact, noise);
    const int dimension = 1 << arity;
    const auto endpoint = UniformTestPtm(DecoderFaultModelMode::UNIFORM_GENERAL, arity, false);
    const double endpointInfidelity = (dimension * dimension - endpoint.trace()) / (dimension * (dimension + 1.0));
    for (double target : {.001, endpointInfidelity}) {
      noise.localization().UpdateNoiseParameter(target, 0);
      original.RefreshDecoderWeights(noise);
      reduced.RefreshDecoderWeights(noise);
      for (std::size_t pattern = 0; pattern < (1U << (2 * arity - 1)); ++pattern) {
        std::vector<Detector> defects;
        for (int bit = 1; bit < 2 * arity; ++bit) {
          if (pattern & (1U << (bit - 1))) {
            defects.push_back(Detector{{QubitCoordinates{static_cast<std::uint16_t>(bit)}, {0}}});
          }
        }
        DecoderDiagnostic left;
        DecoderDiagnostic right;
        EXPECT_EQ(original.DecodeWithDiagnostics(defects, left), reduced.DecodeWithDiagnostics(defects, right));
        EXPECT_EQ(original.Decode(defects), reduced.Decode(defects));
        EXPECT_EQ(reduced.Clone()->Decode(defects), reduced.Decode(defects));
        EXPECT_EQ(left.detectors, right.detectors);
        EXPECT_EQ(left.singleFaultLift, right.singleFaultLift);
        EXPECT_EQ(left.predictedFlips, right.predictedFlips);
        ASSERT_EQ(left.edges.size(), right.edges.size());
        ASSERT_FALSE(left.edges.empty());
        EXPECT_LT(left.edges.front().weight, 20.0);
        for (std::size_t i = 0; i < left.edges.size(); ++i) {
          EXPECT_EQ(left.edges[i].first, right.edges[i].first);
          EXPECT_EQ(left.edges[i].second, right.edges[i].second);
          EXPECT_NEAR(left.edges[i].weight, right.edges[i].weight, EDGE_WEIGHT_TOLERANCE);
          EXPECT_EQ(left.edges[i].selected, right.edges[i].selected);
          EXPECT_EQ(left.edges[i].operationLabels, right.edges[i].operationLabels);
          EXPECT_EQ(left.edges[i].syntheticBoundary, right.edges[i].syntheticBoundary);
        }
      }
    }
    if (arity == 1) {
      // Marginalize logical parity so the detector's two alternatives merge above probability 1/2.
      auto marginalFull = full;
      auto marginalCompact = compact;
      for (auto* calibration : {&marginalFull, &marginalCompact}) {
        for (auto& event : calibration->events) {
          for (auto& outcome : event.outcomes) {
            outcome.observables.clear();
          }
        }
      }
      MWPM first(marginalFull, noise);
      MWPM second(marginalCompact, noise);
      DecoderDiagnostic left;
      DecoderDiagnostic right;
      EXPECT_EQ(first.DecodeWithDiagnostics({}, left), second.DecodeWithDiagnostics({}, right));
      EXPECT_EQ(first.Decode({}), second.Decode({}));
      ASSERT_EQ(left.edges.size(), 1);
      ASSERT_EQ(right.edges.size(), 1);
      EXPECT_LT(left.edges.front().weight, 0.0);
      EXPECT_NEAR(left.edges.front().weight, right.edges.front().weight, EDGE_WEIGHT_TOLERANCE);
      EXPECT_EQ(left.edges.front().selected, right.edges.front().selected);
    }
    noise.localization().UpdateNoiseParameter(.0001, 0);
    original.RefreshDecoderWeights(noise);
    reduced.RefreshDecoderWeights(noise);
    EXPECT_EQ(original.Decode({}), reduced.Decode({}));
    noise.localization().UpdateNoiseParameter(0.0, 0);
    reduced.RefreshDecoderWeights(noise);
    EXPECT_TRUE(reduced.Decode({}).empty());
    // Marginalized or irrelevant sites can map every literal operation to the clean outcome.
    for (auto clean : {full, compact}) {
      for (auto& event : clean.events) {
        FaultOutcome outcome;
        outcome.probability = 1.0;
        event.outcomes = {outcome};
      }
      EXPECT_NO_THROW(MWPM(clean, noise));
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Mode aliases and incomplete raw calibration retain explicit contracts.
////////////////////////////////////////////////////////////
TEST(DecoderFaultModel, IdentifiersAndCalibrationContracts) {
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("MWPM(Adaptive)"), "MWPM");
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("MWPM(UniformGeneral)"), "MWPM(UniformGeneral)");
  EXPECT_EQ(Decoding::ConstructDecoderIdentifier("MWPM(UniformPauli)"), "MWPM(UniformPauli)");
  EXPECT_THROW(Decoding({"MWPM(Unknown)"}), std::invalid_argument);
  Noise noise("Depolarizing[GateLevel]", {.001, .001, 1});
  Decoding uniform({"MWPM(UniformGeneral)"});
  EXPECT_THROW(uniform.Initialize({}, noise), std::invalid_argument);
  Encoding repetition("RepetitionCode(X|3)");
  EXPECT_TRUE(repetition().CheckDecoderSupport({"MWPM(UniformGeneral)", "MWPM(UniformPauli)", "MWPM(Adaptive)"}));
  EXPECT_FALSE(repetition().DecoderPreservesCodeDistance("MWPM(UniformGeneral)"));
  EXPECT_THROW(repetition().CheckDecoderSupport({"NATIVE(Unknown)"}), std::invalid_argument);
  EXPECT_EQ(
      repetition().DecoderPreservesCodeDistance("MWPM"), repetition().DecoderPreservesCodeDistance("MWPM(Adaptive)"));
}

////////////////////////////////////////////////////////////
/// @brief Heterogeneous absolute metrics retain per-site arity, identity mass and branch shares of the total mass.
////////////////////////////////////////////////////////////
TEST(DecoderFaultModel, HeterogeneousLocalMetrics) {
  const auto filename = WriteTestNoiseConfigFile("uniform-mwpm-local-metrics.json", R"json({
    "useTwoQubitChannels": true, "relativePhysicalMetricValues": false,
    "logicalNoise": {"gates": "ALL", "initialization": false, "measurement": false},
    "physicalNoise": [
      {"gateType": "H", "channel": "AmplitudeDamping", "channelInfidelity": 0.01},
      {"gateType": "CNOT", "channel": "Depolarizing", "channelInfidelity": 0.05}
    ]
  })json");
  Noise noise(filename, {.001, .1, 2}, "ChannelInfidelity(AVG)");
  Encoding encoding("None");
  const PauliEigenstate initialization{{{0}, {'Z', true}}, {{1}, {'Z', true}}};
  encoding().Initialize(
      {{"local", {{{"H", {{0}}}}, {{"CNOT", {{0}, {1}}}}, {{"Z", {{1}}}}}}},
      {{initialization, {{{false, {{{0}, 'Z'}}}, "local"}}}},
      noise,
      false,
      false,
      "StabilizerState");
  noise.localization().Initialize(encoding, noise);
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  ASSERT_EQ(schedule.size(), 2);
  for (auto mode : {DecoderFaultModelMode::UNIFORM_GENERAL, DecoderFaultModelMode::UNIFORM_PAULI}) {
    DecoderFaultCalibration calibration{mode, {}};
    std::vector<double> probabilities;
    double totalMass = 0.0;
    for (std::size_t site = 0; site < schedule.size(); ++site) {
      const auto& location = schedule[site].first;
      const int arity = FaultOutcomeChannelArity(noise, location);
      const auto endpoint = DecoderUniformEndpoint(mode, arity);
      const double target = noise.localization().GetEncodedLocalizedMultipliers().at(site);
      const double mass = DecoderUniformMixtureParameter(mode, arity, target, noise.GetPhysicalMetric());
      probabilities.push_back(.25 * (1.0 - endpoint.at("I")) * mass);
      totalMass += mass;
      for (const auto& [label, weight] : endpoint) {
        FaultEvent event;
        event.circuitLocation = location;
        event.faultOperationType = label;
        FaultOutcome clean;
        FaultOutcome error;
        clean.probability = ((label == "I") ? 1.0 : .75);
        error.probability = ((label == "I") ? 0.0 : .25);
        error.branchId = 1;
        error.detectors = {Detector{{QubitCoordinates{static_cast<std::uint16_t>(site)}, {0}}}};
        event.outcomes = {clean, error};
        calibration.events.push_back(event);
      }
    }
    MWPM decoder(calibration, noise);
    DecoderDiagnostic diagnostic;
    decoder.DecodeWithDiagnostics({}, diagnostic);
    ASSERT_EQ(diagnostic.edges.size(), 2);
    for (const auto& edge : diagnostic.edges) {
      const auto site = diagnostic.detectors.at(edge.first).begin()->first.front();
      const double probability = probabilities.at(site) / totalMass;
      EXPECT_NEAR(edge.weight, std::log((1.0 - probability) / probability), ROUNDING_TOLERANCE);
    }
    auto incomplete = calibration;
    incomplete.events.pop_back();
    EXPECT_THROW(MWPM(incomplete, noise), std::invalid_argument);
  }
}

////////////////////////////////////////////////////////////
/// @brief Aggregate and cross-readout memory runs return accepted trials for all three MWPM modes: six contexts for
/// Memory(AVG) and one for Memory(+X|-Y).
////////////////////////////////////////////////////////////
TEST(DecoderFaultModel, AggregateAndCrossReadoutContextsForAllModes) {
  for (const std::string scheme :
       {"RepetitionCode(X|3)", "RepetitionCode(Z|3)", "SteaneCode(1|1)", "RotatedSurfaceCode(3)"}) {
    for (const std::string context : {"Memory(AVG)", "Memory(+X|-Y)"}) {
      SCOPED_TRACE(scheme + context);
      Memory memory(
          context,
          "Depolarizing[CodeCapacity]",
          {.001, .001, 1},
          "ChannelInfidelity(AVG)",
          scheme,
          {"MWPM(Adaptive)", "MWPM(UniformGeneral)", "MWPM(UniformPauli)"},
          "StabilizerState",
          false);
      const auto result = memory.Run("StabilizerState");
      EXPECT_EQ(result.acceptedTrials.size(), 3);
      const auto expected = ((context == "Memory(AVG)") ? 6U : 1U);
      for (const std::string mode : {"MWPM", "MWPM(UniformGeneral)", "MWPM(UniformPauli)"}) {
        EXPECT_EQ(result.acceptedTrials.at(mode).size(), expected);
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Literal encoded singleton trials preserve complete-versus-reduced joint effects.
////////////////////////////////////////////////////////////
TEST(DecoderFaultModel, EncodedLiteralCatalogueEquivalence) {
  for (int arity : {1, 2}) {
    for (auto placement : {NoisePlacement::BEFORE, NoisePlacement::AFTER}) {
      for (char axis : {'X', 'Y', 'Z'}) {
        for (bool positive : {false, true}) {
          for (char measured : {axis, (axis == 'X') ? 'Y' : 'X'}) {
            SCOPED_TRACE(
                std::to_string(arity) + NoisePlacementToString(placement) + axis + (positive ? "+" : "-") + measured);
            Noise noise(
                (arity == 1) ? "Depolarizing[CircuitLevel]" : "Depolarizing[CircuitLevel(1)]",
                {.001, .001, 1},
                "ChannelInfidelity(WRST)",
                placement);
            Encoding encoding("RepetitionCode(Z|3)");
            const PauliEigenstate initialization{{{0, 0}, {axis, positive}}};
            const PauliOperator observable{false, {{{0, 0}, measured}}};
            encoding().Initialize(
                {{"literal", {{{"I", {{0, 0}}}}}}},
                {{initialization, {{observable, "literal"}}}},
                noise,
                false,
                false,
                "StabilizerState");
            noise.localization().Initialize(encoding, noise);
            auto& correction = dynamic_cast<ErrorCorrectionCodeBase&>(encoding());
            const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
            const auto site = std::find_if(schedule.begin(), schedule.end(), [&](const auto& entry) {
              return FaultOutcomeChannelArity(noise, entry.first) == arity;
            });
            ASSERT_NE(site, schedule.end());
            const auto siteIndex = static_cast<std::size_t>(std::distance(schedule.begin(), site));
            DecoderFaultCalibration full{DecoderFaultModelMode::UNIFORM_GENERAL, {}, true};
            DecoderFaultCalibration reduced{DecoderFaultModelMode::UNIFORM_GENERAL, {}, false};
            const auto compact = DecoderUniformEndpoint(reduced.mode, arity);
            const auto& labels = GetSerializedFaultOperationLabelIndexMap();
            for (const auto& [label, weight] : DecoderUniformEndpoint(full.mode, arity, true)) {
              SampledFaultConfiguration configuration;
              auto& cycle = configuration[site->first.cycleIndex];
              auto& slot =
                  ((noise.localization().GetEncodedLocalizedNoisePlacement(siteIndex) == NoisePlacement::BEFORE)
                       ? cycle.first
                       : cycle.second);
              slot.first.push_back(siteIndex);
              slot.second.push_back(labels.at(label));
              FaultEvent event;
              event.circuitLocation = site->first;
              event.faultOperationType = label;
              event.outcomes =
                  correction.ComputeFaultConfigurationOutcomes(configuration, noise, initialization, observable);
              full.events.push_back(event);
              if (compact.contains(label)) {
                reduced.events.push_back(event);
              }
            }
            const auto first = CanonicalizeDecoderFaults(full, noise);
            const auto second = CanonicalizeDecoderFaults(reduced, noise);
            ASSERT_EQ(first.front().outcomes.size(), second.front().outcomes.size());
            for (std::size_t i = 0; i < first.front().outcomes.size(); ++i) {
              EXPECT_EQ(first.front().outcomes[i].detectors, second.front().outcomes[i].detectors);
              EXPECT_EQ(first.front().outcomes[i].observables, second.front().outcomes[i].observables);
              EXPECT_NEAR(
                  first.front().outcomes[i].probability,
                  second.front().outcomes[i].probability,
                  COMPACT_OUTCOME_TOLERANCE);
            }
          }
        }
      }
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Uniform graphs reuse literal calibration across original channels, copies and reopened contexts.
////////////////////////////////////////////////////////////
TEST(DecoderFaultModel, EncodingModesAndChannelIndependence) {
  for (const std::string scheme :
       {"RepetitionCode(X|3)", "RepetitionCode(Z|3)", "SteaneCode(1|1)", "RotatedSurfaceCode(3)"}) {
    SCOPED_TRACE(scheme);
    for (const std::string localization : {"GateLevel", "GateLevel(1)"}) {
      SCOPED_TRACE(localization);
      std::map<std::string, DecoderDiagnostic> saved;
      for (const std::string channel : {"Depolarizing", "AmplitudeDamping"}) {
        Noise noise(channel + "[" + localization + "]", {.001, .001, 1}, "ChannelInfidelity(AVG)");
        Encoding encoding(scheme);
        const PauliEigenstate initialization{{{0, 0}, {'Z', true}}};
        const PauliOperator observable{false, {{{0, 0}, 'Z'}}};
        encoding().Initialize(
            {{"UniformModes", {{{"I", {{0, 0}}}}}}},
            {{initialization, {{observable, "UniformModes"}}}},
            noise,
            false,
            false,
            "StabilizerState");
        noise.localization().Initialize(encoding, noise);
        noise.localization().UpdateNoiseParameter(.001, 0);
        Decoding decoding({"MWPM", "MWPM(UniformGeneral)", "MWPM(UniformPauli)"});
        std::map<std::string, DecoderDiagnostic> diagnostics;
        decoding.SetDiagnosticOutput(&diagnostics);
        decoding.Initialize(encoding, noise, "UniformModes");
        const auto corrections = decoding.Decode({});
        ASSERT_EQ(corrections.size(), 3);
        Decoding copied(decoding);
        EXPECT_EQ(copied.Decode({}), corrections);
        Decoding reopened({"MWPM(UniformGeneral)", "MWPM(UniformPauli)"});
        reopened.Initialize(encoding, noise, "UniformModes");
        for (const std::string mode : {"MWPM(UniformGeneral)", "MWPM(UniformPauli)"}) {
          EXPECT_EQ(reopened.Decode({}).at(mode), corrections.at(mode));
          if (saved.contains(mode)) {
            const auto& first = saved.at(mode);
            const auto& second = diagnostics.at(mode);
            EXPECT_EQ(first.detectors, second.detectors);
            ASSERT_EQ(first.edges.size(), second.edges.size());
            for (std::size_t i = 0; i < first.edges.size(); ++i) {
              EXPECT_EQ(first.edges[i].first, second.edges[i].first);
              EXPECT_EQ(first.edges[i].second, second.edges[i].second);
              EXPECT_DOUBLE_EQ(first.edges[i].weight, second.edges[i].weight);
            }
          }
          saved[mode] = diagnostics.at(mode);
        }
      }
    }
  }
}
