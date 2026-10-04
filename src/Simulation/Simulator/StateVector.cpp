////////////////////////////////////////////////////////////
/// @file StateVector.cpp
/// @brief Pure statevector quantum simulator backed by QuEST.
///
/// Provides pure-state evolution, measurement and observables with QuEST
/// statevectors. Direct noise evolution applies unitary channels exactly and samples
/// general trace-preserving channels as normalized Kraus trajectories.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "StateVector.hpp"

#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Utility/Numeric.hpp>

#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

StateVector::StateVector(const uint64_t numQubits, std::mt19937 rng) : rng(std::move(rng)), allocatedQubits(numQubits) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  const int questNumQubits = CheckedIntegerCast<int>(numQubits, "StateVector numQubits");
  qureg = createQureg(questNumQubits);
  initZeroState(qureg);
}

StateVector::StateVector(const StateVector& other)
    : SimulatorBase(other), rng(other.rng), allocatedQubits(other.allocatedQubits) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  qureg = createCloneQureg(other.qureg);
}

void StateVector::ReseedMeasurementRNG(const std::optional<std::uint64_t> seed) {
  ReseedRandomEngine(rng, seed);
}

void StateVector::Evolve(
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

void StateVector::Evolve(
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

void StateVector::Evolve(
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

void StateVector::ApplyLocalizedChannels(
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
      targets.push_back(CheckedIntegerCast<int>(target, "StateVector::ApplyLocalizedChannels target qubit"));
    }
    const auto& channel = noise.GetChannel(channelIndex);
    const std::size_t numChannelQubits = targets.size();
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectivePhysicalMetricValue, numChannelQubits, noise.GetPhysicalMetric());
    const auto& operators = channel().GetQuestKrausMatrices(channelInfidelity, numChannelQubits);
    if (operators.size() == 1) {
      applyCompMatr(qureg, targets, *operators.front());
    } else {
      ApplyKrausTrajectory(targets, operators);
    }
  }
}

void StateVector::ApplyKrausTrajectory(
    const std::vector<int>& targets,
    const std::vector<std::shared_ptr<CompMatr>>& operators) {
  if (trajectoryScratch.numQubits != qureg.numQubits) {
    if (trajectoryScratch.numQubits > 0) {
      destroyQureg(trajectoryScratch);
      trajectoryScratch = Qureg{};
    }
    trajectoryScratch = createQureg(qureg.numQubits);
  }
  double remaining = std::generate_canonical<double, std::numeric_limits<double>::digits>(rng);
  double totalProbability = 0.0;
  double lastProbability = 0.0;
  std::size_t lastPositive = 0;
  for (std::size_t index = 0; index < operators.size(); ++index) {
    setQuregToClone(trajectoryScratch, qureg);
    leftapplyCompMatr(trajectoryScratch, targets, *operators[index]);
    const double probability = calcTotalProb(trajectoryScratch);
    totalProbability += probability;
    if (!IsFiniteDistributionDouble(probability) || probability < 0.0 || totalProbability > 1.0 + 1e-10) {
      throw std::runtime_error("StateVector::ApplyKrausTrajectory: invalid branch probability");
    }
    if (probability == 0.0) {
      continue;
    }
    lastPositive = index;
    lastProbability = probability;
    if (remaining < probability) {
      qcomp factor = 1.0 / std::sqrt(probability);
      setQuregToWeightedSum(trajectoryScratch, &factor, &trajectoryScratch, 1);
      std::swap(qureg, trajectoryScratch);
      return;
    }
    remaining -= probability;
  }
  // Only a roundoff-sized deficit may close the final CDF interval. Never prune
  // positive branches or normalize a materially non-trace-preserving map.
  if (lastProbability == 0.0 || std::abs(totalProbability - 1.0) > 1e-10 || remaining > 1e-10) {
    throw std::runtime_error("StateVector::ApplyKrausTrajectory: incomplete branch probabilities");
  }
  if (lastPositive + 1 != operators.size()) {
    setQuregToClone(trajectoryScratch, qureg);
    leftapplyCompMatr(trajectoryScratch, targets, *operators[lastPositive]);
  }
  qcomp factor = 1.0 / std::sqrt(lastProbability);
  setQuregToWeightedSum(trajectoryScratch, &factor, &trajectoryScratch, 1);
  std::swap(qureg, trajectoryScratch);
}

std::unique_ptr<SimulatorBase> StateVector::Clone() const {
  return std::make_unique<StateVector>(*this);
}

StateVector& StateVector::operator=(const StateVector& other) {
  if (this == &other) {
    return *this;
  }
  if (trajectoryScratch.numQubits > 0) {
    destroyQureg(trajectoryScratch);
    trajectoryScratch = Qureg{};
  }
  if (qureg.numQubits > 0) {
    destroyQureg(qureg);
    qureg = Qureg{};
  }
  SimulatorBase::operator=(other);
  rng = other.rng;
  allocatedQubits = other.allocatedQubits;
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  qureg = createCloneQureg(other.qureg);
  return *this;
}

StateVector::~StateVector() {
  if (trajectoryScratch.numQubits > 0) {
    destroyQureg(trajectoryScratch);
  }
  if (qureg.numQubits > 0) {
    destroyQureg(qureg);
    qureg = Qureg{};
  }
}

uint64_t StateVector::GetNumQubits() const {
  return qureg.numQubits;
}

void StateVector::AddQubits(const std::uint64_t additionalQubits) {
  if (additionalQubits == 0) {
    return;
  }
  const std::uint64_t requiredNumQubits = GetNumQubits() + additionalQubits;
  EmbedStateVectorIntoLargerQureg(qureg, requiredNumQubits);
  allocatedQubits = std::max(allocatedQubits, requiredNumQubits);
}

void StateVector::H(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyHadamard(qureg, CheckedIntegerCast<int>(q, "StateVector::H qubit id"));
  }
}

void StateVector::S(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyS(qureg, CheckedIntegerCast<int>(q, "StateVector::S qubit id"));
  }
}

void StateVector::CNOT(const std::vector<std::uint64_t>& qubits) {
  ValidateOperationPairs(qubits);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    const int control = CheckedIntegerCast<int>(qubits[i], "StateVector::CNOT control qubit id");
    const int target = CheckedIntegerCast<int>(qubits[i + 1], "StateVector::CNOT target qubit id");
    applyControlledPauliX(qureg, control, target);
  }
}

void StateVector::CZ(const std::vector<std::uint64_t>& qubits) {
  ValidateOperationPairs(qubits);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    const int control = CheckedIntegerCast<int>(qubits[i], "StateVector::CZ control qubit id");
    const int target = CheckedIntegerCast<int>(qubits[i + 1], "StateVector::CZ target qubit id");
    applyControlledPauliZ(qureg, control, target);
  }
}

void StateVector::CY(const std::vector<std::uint64_t>& qubits) {
  ValidateOperationPairs(qubits);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    const int control = CheckedIntegerCast<int>(qubits[i], "StateVector::CY control qubit id");
    const int target = CheckedIntegerCast<int>(qubits[i + 1], "StateVector::CY target qubit id");
    applyControlledPauliY(qureg, control, target);
  }
}

void StateVector::SWAP(const std::vector<std::uint64_t>& qubits) {
  ValidateOperationPairs(qubits);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    const int firstQubit = CheckedIntegerCast<int>(qubits[i], "StateVector::SWAP first qubit id");
    const int secondQubit = CheckedIntegerCast<int>(qubits[i + 1], "StateVector::SWAP second qubit id");
    applySwap(qureg, firstQubit, secondQubit);
  }
}

void StateVector::Z(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliZ(qureg, CheckedIntegerCast<int>(q, "StateVector::Z qubit id"));
  }
}

void StateVector::X(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliX(qureg, CheckedIntegerCast<int>(q, "StateVector::X qubit id"));
  }
}

void StateVector::Y(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliY(qureg, CheckedIntegerCast<int>(q, "StateVector::Y qubit id"));
  }
}

std::vector<std::int8_t> StateVector::MZ(const std::vector<std::uint64_t>& qubits) {
  std::vector<std::int8_t> outcomes;
  outcomes.reserve(qubits.size());
  for (const auto q : qubits) {
    const int target = CheckedIntegerCast<int>(q, "StateVector::MZ qubit id");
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

double StateVector::PeekPauliExpectation(const PauliOperator& pauli) const {
  std::string pauliLetters;
  std::vector<int> targets;
  pauliLetters.reserve(pauli.second.size());
  targets.reserve(pauli.second.size());
  for (const auto& [supportQubit, supportLetter] : pauli.second) {
    if (supportLetter == 'I') {
      continue;
    }
    pauliLetters.push_back(supportLetter);
    const std::uint64_t target = const_cast<StateVector*>(this)->GetQubitID(supportQubit);
    targets.push_back(CheckedIntegerCast<int>(target, "StateVector::PeekPauliExpectation target qubit"));
  }
  if (pauliLetters.empty()) {
    return 1.0;
  }
  return calcExpecPauliStr(qureg, getPauliStr(pauliLetters, targets));
}

void StateVector::EmbedStateVectorIntoLargerQureg(Qureg& qureg, const std::uint64_t newNumQubits) {
  if (newNumQubits <= static_cast<std::uint64_t>(qureg.numQubits)) {
    return;
  }
  const int questNumQubits =
      CheckedIntegerCast<int>(newNumQubits, "StateVector::EmbedStateVectorIntoLargerQureg numQubits");
  const qindex oldNumAmps = qureg.numAmps;
  Qureg enlarged = createQureg(questNumQubits);
  initZeroState(enlarged);
  const std::vector<qcomp> preserved = getQuregAmps(qureg, 0, oldNumAmps);
  setQuregAmps(enlarged, 0, preserved);
  destroyQureg(qureg);
  qureg = enlarged;
}
