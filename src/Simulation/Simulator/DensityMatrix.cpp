////////////////////////////////////////////////////////////
/// @file DensityMatrix.cpp
/// @brief Density-matrix quantum simulator backed by QuEST.
///
/// Implements mixed-state evolution, measurement and observables using QuEST
/// density registers. Kraus channels act directly on the state, while the common
/// simulator interface supplies circuit execution and seeded measurement control.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "DensityMatrix.hpp"

#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "SimulatorBase.hpp"

DensityMatrix::DensityMatrix(const uint64_t numQubits, std::mt19937 rng) : rng(std::move(rng)) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const int questNumQubits = CheckedIntegerCast<int>(numQubits, "DensityMatrix numQubits");
  qureg = createDensityQureg(questNumQubits);
  initZeroState(qureg);
}

DensityMatrix::DensityMatrix(const DensityMatrix& other) : SimulatorBase(other), rng(other.rng) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  qureg = createCloneQureg(other.qureg);
}

void DensityMatrix::ReseedMeasurementRNG(const std::optional<std::uint64_t> seed) {
  ReseedRandomEngine(rng, seed);
}

void DensityMatrix::Evolve(
    const PreparedCircuit& circuit,
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise) {
  (void)faultConfiguration;
  ValidatePreparedCircuit(circuit);
  if (executionRecord)
    RecordExecution(circuit, nullptr, &noise, noisyCycleIndex);
  const double channelInfidelity = std::get<0>(noise.localization().GetNoiseParameter());
  for (std::size_t i = 0; i < PreparedCircuitDepth(circuit); ++i) {
    const auto& [preNoiseIndices, postNoiseIndices] =
        noise.localization().GetEncodedLocalizedScheduleIndices(noisyCycleIndex);
    ApplyLocalizedChannels(noise, channelInfidelity, preNoiseIndices);
    ApplyPreparedCycle(circuit, i);
    ApplyLocalizedChannels(noise, channelInfidelity, postNoiseIndices);
    ++cycleIndex;
    ++noisyCycleIndex;
  }
}

void DensityMatrix::Evolve(
    const CircuitLayout& circuitLayout,
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise) {
  (void)faultConfiguration;
  if (executionRecord)
    RecordExecution(*PrepareCircuit(circuitLayout), nullptr, &noise, noisyCycleIndex);

  const double channelInfidelity = std::get<0>(noise.localization().GetNoiseParameter());
  for (const auto& instructionCycle : circuitLayout) {
    const auto& [preNoiseIndices, postNoiseIndices] =
        noise.localization().GetEncodedLocalizedScheduleIndices(noisyCycleIndex);
    ApplyLocalizedChannels(noise, channelInfidelity, preNoiseIndices);

    ApplyInstructionCycle(instructionCycle);
    ApplyLocalizedChannels(noise, channelInfidelity, postNoiseIndices);

    cycleIndex++;
    noisyCycleIndex++;
  }
}

void DensityMatrix::Evolve(
    const std::vector<CircuitLayout>& instructionCycleCircuits,
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise) {
  (void)faultConfiguration;
  if (executionRecord)
    RecordExecution(*PrepareCircuit(instructionCycleCircuits), nullptr, &noise, noisyCycleIndex);

  const double channelInfidelity = std::get<0>(noise.localization().GetNoiseParameter());

  std::size_t maxDepth = 0;
  for (const auto& instructionCycleCircuit : instructionCycleCircuits) {
    maxDepth = std::max(maxDepth, instructionCycleCircuit.size());
  }

  for (std::size_t i = 0; i < maxDepth; i++) {
    const auto& [preNoiseIndices, postNoiseIndices] =
        noise.localization().GetEncodedLocalizedScheduleIndices(noisyCycleIndex);
    ApplyLocalizedChannels(noise, channelInfidelity, preNoiseIndices);

    for (const auto& instructionCycleCircuit : instructionCycleCircuits) {
      if (i >= instructionCycleCircuit.size()) {
        continue;
      }
      ApplyInstructionCycle(instructionCycleCircuit[i]);
    }
    ApplyLocalizedChannels(noise, channelInfidelity, postNoiseIndices);

    cycleIndex++;
    noisyCycleIndex++;
  }
}

void DensityMatrix::ApplyLocalizedChannels(
    const Noise& noise,
    const double channelInfidelity,
    const std::vector<std::size_t>& localizedIndices) {
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedMultipliers = noise.localization().GetEncodedLocalizedMultipliers();
  for (const auto localizedIndex : localizedIndices) {
    const auto& [location, channelIndex] = schedule.at(localizedIndex);
    const double configuredPhysicalMetricValue = localizedMultipliers.at(localizedIndex);
    const double effectivePhysicalMetricValue =
        (noise.RelativePhysicalMetricValues() ? configuredPhysicalMetricValue * channelInfidelity
                                              : configuredPhysicalMetricValue);
    AddQubits(std::unordered_set<QubitCoordinates, ProjectHash<QubitCoordinates>>(location.qubits.begin(), location.qubits.end()));
    std::vector<int> targets;
    targets.reserve(location.qubits.size());
    // Channel matrices use the first target as their leftmost tensor factor; QuEST orders targets least-significant first.
    for (auto coordinate = location.qubits.rbegin(); coordinate != location.qubits.rend(); ++coordinate) {
      const std::uint64_t target = qubitCoordinateToID.at(*coordinate);
      targets.push_back(CheckedIntegerCast<int>(target, "DensityMatrix::ApplyLocalizedChannels target qubit"));
    }
    const auto& channel = noise.GetChannel(channelIndex);
    const std::size_t numChannelQubits = targets.size();
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectivePhysicalMetricValue, numChannelQubits, noise.GetPhysicalMetric());
    if (channel().IsUnitary()) {
      applyCompMatr(qureg, targets, channel().GetQuestCompMatr(channelInfidelity, numChannelQubits));
    } else {
      mixKrausMap(qureg, targets, channel().GetQuestKrausMap(channelInfidelity, numChannelQubits));
    }
  }
}

std::unique_ptr<SimulatorBase> DensityMatrix::Clone() const {
  return std::make_unique<DensityMatrix>(*this);
}

DensityMatrix& DensityMatrix::operator=(const DensityMatrix& other) {
  if (this == &other) {
    return *this;
  }
  if (qureg.numQubits > 0) {
    destroyQureg(qureg);
    qureg = Qureg{};
  }
  SimulatorBase::operator=(other);
  rng = other.rng;
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  qureg = createCloneQureg(other.qureg);
  return *this;
}

DensityMatrix::~DensityMatrix() {
  if (qureg.numQubits > 0) {
    destroyQureg(qureg);
    qureg = Qureg{};
  }
}

uint64_t DensityMatrix::GetNumQubits() const {
  return qureg.numQubits;
}

void DensityMatrix::AddQubits(const std::uint64_t additionalQubits) {
  if (additionalQubits == 0) {
    return;
  }
  const std::uint64_t requiredNumQubits = GetNumQubits() + additionalQubits;
  DensityMatrix::EmbedDensityMatrixIntoLargerQureg(qureg, requiredNumQubits);
}

void DensityMatrix::H(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyHadamard(qureg, CheckedIntegerCast<int>(q, "DensityMatrix::H qubit id"));
  }
}

void DensityMatrix::S(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyS(qureg, CheckedIntegerCast<int>(q, "DensityMatrix::S qubit id"));
  }
}

void DensityMatrix::CNOT(const std::vector<std::uint64_t>& qubits) {
  ValidateOperationPairs(qubits);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    const int control = CheckedIntegerCast<int>(qubits[i], "DensityMatrix::CNOT control qubit id");
    const int target = CheckedIntegerCast<int>(qubits[i + 1], "DensityMatrix::CNOT target qubit id");
    applyControlledPauliX(qureg, control, target);
  }
}

void DensityMatrix::CZ(const std::vector<std::uint64_t>& qubits) {
  ValidateOperationPairs(qubits);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    const int control = CheckedIntegerCast<int>(qubits[i], "DensityMatrix::CZ control qubit id");
    const int target = CheckedIntegerCast<int>(qubits[i + 1], "DensityMatrix::CZ target qubit id");
    applyControlledPauliZ(qureg, control, target);
  }
}

void DensityMatrix::CY(const std::vector<std::uint64_t>& qubits) {
  ValidateOperationPairs(qubits);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    const int control = CheckedIntegerCast<int>(qubits[i], "DensityMatrix::CY control qubit id");
    const int target = CheckedIntegerCast<int>(qubits[i + 1], "DensityMatrix::CY target qubit id");
    applyControlledPauliY(qureg, control, target);
  }
}

void DensityMatrix::SWAP(const std::vector<std::uint64_t>& qubits) {
  ValidateOperationPairs(qubits);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    const int firstQubit = CheckedIntegerCast<int>(qubits[i], "DensityMatrix::SWAP first qubit id");
    const int secondQubit = CheckedIntegerCast<int>(qubits[i + 1], "DensityMatrix::SWAP second qubit id");
    applySwap(qureg, firstQubit, secondQubit);
  }
}

void DensityMatrix::Z(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliZ(qureg, CheckedIntegerCast<int>(q, "DensityMatrix::Z qubit id"));
  }
}

void DensityMatrix::X(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliX(qureg, CheckedIntegerCast<int>(q, "DensityMatrix::X qubit id"));
  }
}

void DensityMatrix::Y(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliY(qureg, CheckedIntegerCast<int>(q, "DensityMatrix::Y qubit id"));
  }
}

void DensityMatrix::RZ(const std::vector<std::uint64_t>& qubits) {
  if (ConditionedMeasurementsActive()) {
    SimulatorBase::RZ(qubits);
    return;
  }
  for (const auto q : qubits) {
    mixDamping(qureg, CheckedIntegerCast<int>(q, "DensityMatrix::RZ qubit id"), 1.0);
  }
}

std::vector<std::int8_t> DensityMatrix::MZ(const std::vector<std::uint64_t>& qubits) {
  std::vector<std::int8_t> outcomes;
  outcomes.reserve(qubits.size());
  for (const auto q : qubits) {
    const int target = CheckedIntegerCast<int>(q, "DensityMatrix::MZ qubit id");
    double plusProbability = 0.0;
    double minusProbability = 0.0;
    plusProbability = calcProbOfQubitOutcome(qureg, target, 0);
    minusProbability = calcProbOfQubitOutcome(qureg, target, 1);
    const MeasurementControl control = PrepareMeasurement(
        plusProbability,
        minusProbability,
        q);

    bool measuredOne = false;
    if (control.forcedMeasurementEigenvalue.has_value()) {
      measuredOne = (control.forcedMeasurementEigenvalue.value() < 0);
    } else if (minusProbability <= MEASUREMENT_BRANCH_TOLERANCE) {
      measuredOne = false;
    } else if (plusProbability <= MEASUREMENT_BRANCH_TOLERANCE) {
      measuredOne = true;
    } else {
      std::bernoulli_distribution sampleMeasuredOne(std::clamp(minusProbability, 0.0, 1.0));
      measuredOne = sampleMeasuredOne(rng);
    }
    applyForcedQubitMeasurement(qureg, target, measuredOne ? 1 : 0);
    outcomes.push_back(CompleteMeasurement(
        control, measuredOne ? std::int8_t{-1} : std::int8_t{1}, plusProbability, minusProbability, target));
  }
  return outcomes;
}

double DensityMatrix::PeekPauliExpectation(const PauliOperator& pauli) const {
  std::string pauliLetters;
  std::vector<int> targets;
  pauliLetters.reserve(pauli.second.size());
  targets.reserve(pauli.second.size());
  for (const auto& [supportQubit, supportLetter] : pauli.second) {
    if (supportLetter == 'I') {
      continue;
    }
    pauliLetters.push_back(supportLetter);
    const std::uint64_t target = const_cast<DensityMatrix*>(this)->GetQubitID(supportQubit);
    targets.push_back(CheckedIntegerCast<int>(target, "DensityMatrix::PeekPauliExpectation target qubit"));
  }
  if (pauliLetters.empty()) {
    return 1.0;
  }
  return calcExpecPauliStr(qureg, getPauliStr(pauliLetters, targets));
}

void DensityMatrix::EmbedDensityMatrixIntoLargerQureg(Qureg& qureg, const std::uint64_t newNumQubits) {
  if (newNumQubits <= static_cast<std::uint64_t>(qureg.numQubits)) {
    return;
  }
  const int questNumQubits =
      CheckedIntegerCast<int>(newNumQubits, "DensityMatrix::EmbedDensityMatrixIntoLargerQureg numQubits");
  const qindex oldDimension = static_cast<qindex>(1ULL) << qureg.numQubits;
  Qureg enlarged = createDensityQureg(questNumQubits);
  initZeroState(enlarged);
  const std::vector<std::vector<qcomp>> preserved = getDensityQuregAmps(qureg, 0, 0, oldDimension, oldDimension);
  setDensityQuregAmps(enlarged, 0, 0, preserved);
  destroyQureg(qureg);
  qureg = enlarged;
}
