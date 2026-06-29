////////////////////////////////////////////////////////////
/// @file StateVector.cpp
/// @brief Pure statevector quantum simulator backed by QuEST.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "StateVector.hpp"

#include <Simulation/Noise/Noise.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

StateVector::StateVector(
    const uint64_t numQubits,
    std::mt19937 rng)
    : rng(std::move(rng)),
      allocatedQubits(numQubits) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  qureg = createQureg(static_cast<int>(numQubits));
  initZeroState(qureg);
}

StateVector::StateVector(const StateVector& other)
    : SimulatorBase(other),
      rng(other.rng),
      allocatedQubits(other.allocatedQubits) {
  if (!isQuESTEnvInit()) {
    initQuESTEnv();
  }
  qureg = createCloneQureg(other.qureg);
}

void StateVector::Evolve(
    const std::vector<CircuitLayout>& instructionCycleCircuits,
    const SampledFaultConfiguration& faultConfiguration,
    const Noise& noise) {
  (void)faultConfiguration;

  const double channelInfidelity = std::get<0>(noise.localization().GetNoiseParameter());

  size_t maxDepth = 0;
  for (const auto& instructionCycleCircuit : instructionCycleCircuits) {
    maxDepth = std::max(maxDepth, instructionCycleCircuit.size());
  }

  for (size_t i = 0; i < maxDepth; i++) {
    const auto& [preNoiseIndices, postNoiseIndices] =
        noise.localization().GetEncodedLocalizedScheduleIndices(noisyCycleIndex);
    ApplyLocalizedUnitaryChannels(noise, channelInfidelity, preNoiseIndices);

    for (const auto& instructionCycleCircuit : instructionCycleCircuits) {
      if (i >= instructionCycleCircuit.size()) {
        continue;
      }
      ApplyInstructionCycle(instructionCycleCircuit[i]);
    }
    ApplyLocalizedUnitaryChannels(noise, channelInfidelity, postNoiseIndices);
    cycleIndex++;
    noisyCycleIndex++;
  }
}

void StateVector::ApplyLocalizedUnitaryChannels(
    const Noise& noise,
    const double channelInfidelity,
    const std::vector<std::size_t>& localizedIndices) {
  if (noise.ContainsNonunitaryEffects()) {
    throw std::runtime_error(
        "StateVector::ApplyLocalizedUnitaryChannels: non-unitary direct evolution is not supported on the statevector backend");
  }

  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  const auto& localizedWeights = noise.localization().GetEncodedLocalizedWeights();
  for (const auto localizedIndex : localizedIndices) {
    const auto& [location, channelIndex] = schedule.at(localizedIndex);
    const double configuredInfidelity = localizedWeights.at(localizedIndex);
    const double effectiveInfidelity = noise.RelativeChannelInfidelity()
        ? configuredInfidelity * channelInfidelity
        : configuredInfidelity;
    AddQubits(std::unordered_set<QubitCoordinates>(location.qubits.begin(), location.qubits.end()));
    std::vector<int> targets;
    targets.reserve(location.qubits.size());
    for (const auto& coord : location.qubits) {
      targets.push_back(static_cast<int>(qubitCoordinateToID.at(coord)));
    }
    const auto& channel = noise.GetChannel(channelIndex);
    const std::size_t numChannelQubits = targets.size();
    const double channelInfidelity =
        channel().ResolveChannelInfidelity(effectiveInfidelity, static_cast<int>(numChannelQubits), noise.GetPhysicalMetric());
    applyCompMatr(qureg, targets, channel().GetQuestCompMatr(channelInfidelity, static_cast<int>(numChannelQubits)));
  }
}

std::unique_ptr<SimulatorBase> StateVector::Clone() const {
  return std::make_unique<StateVector>(*this);
}

StateVector& StateVector::operator=(const StateVector& other) {
  if (this == &other) {
    return *this;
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
    applyHadamard(qureg, (int)(q));
  }
}

void StateVector::S(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyS(qureg, (int)(q));
  }
}

void StateVector::CNOT(const std::vector<std::uint64_t>& qubits) {
  for (size_t i = 0; i < qubits.size(); i += 2) {
    applyControlledPauliX(qureg, (int)(qubits[i]), (int)(qubits[i + 1]));
  }
}

void StateVector::CZ(const std::vector<std::uint64_t>& qubits) {
  for (size_t i = 0; i < qubits.size(); i += 2) {
    applyControlledPauliZ(qureg, (int)(qubits[i]), (int)(qubits[i + 1]));
  }
}

void StateVector::CY(const std::vector<std::uint64_t>& qubits) {
  for (size_t i = 0; i < qubits.size(); i += 2) {
    applyControlledPauliY(qureg, (int)(qubits[i]), (int)(qubits[i + 1]));
  }
}

void StateVector::SWAP(const std::vector<std::uint64_t>& qubits) {
  for (size_t i = 0; i < qubits.size(); i += 2) {
    applySwap(qureg, (int)(qubits[i]), (int)(qubits[i + 1]));
  }
}

void StateVector::Z(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliZ(qureg, (int)(q));
  }
}

void StateVector::X(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliX(qureg, (int)(q));
  }
}

void StateVector::Y(const std::vector<std::uint64_t>& qubits) {
  for (const auto q : qubits) {
    applyPauliY(qureg, (int)(q));
  }
}

std::vector<std::int8_t> StateVector::MZ(const std::vector<std::uint64_t>& qubits) {
  std::vector<std::int8_t> outcomes;
  outcomes.reserve(qubits.size());
  constexpr qreal deterministicTolerance = 1e-10;
  for (const auto q : qubits) {
    qreal probability = 0;
    qreal measurement = applyQubitMeasurementAndGetProb(qureg, (int)(q), &probability);
    const bool isRandom = probability > deterministicTolerance && probability < 1.0 - deterministicTolerance;
    if (isRandom) {
      outcomes.push_back(measurement ? static_cast<std::int8_t>(-2) : static_cast<std::int8_t>(2));
    } else {
      outcomes.push_back(measurement ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
    }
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
    targets.push_back(static_cast<int>(const_cast<StateVector*>(this)->GetQubitID(supportQubit)));
  }
  if (pauliLetters.empty()) {
    return 1.0;
  }
  return calcExpecPauliStr(qureg, getPauliStr(pauliLetters, targets));
}

void StateVector::EmbedStateVectorIntoLargerQureg(
    Qureg& qureg,
    const std::uint64_t newNumQubits) {
  if (newNumQubits <= static_cast<std::uint64_t>(qureg.numQubits)) {
    return;
  }
  const qindex oldNumAmps = qureg.numAmps;
  Qureg enlarged = createQureg(static_cast<int>(newNumQubits));
  initZeroState(enlarged);
  const std::vector<qcomp> preserved = getQuregAmps(qureg, 0, oldNumAmps);
  setQuregAmps(enlarged, 0, preserved);
  destroyQureg(qureg);
  qureg = enlarged;
}
