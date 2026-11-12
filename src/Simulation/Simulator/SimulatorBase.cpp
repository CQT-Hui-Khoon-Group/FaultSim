////////////////////////////////////////////////////////////
/// @file SimulatorBase.cpp
/// @brief Shared simulator application programming interface (API) and Clifford gate composition logic.
///
/// Defines common gate dispatch, measurement bookkeeping and execution tracing
/// for all backends. Composite operations expand through the same ordered execution
/// path so batch behavior, seeded replay and recorded operations remain consistent.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "SimulatorBase.hpp"

#include <Simulation/Noise/Channel/ChannelCalculations.hpp>
#include <Simulation/Noise/Noise.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>

////////////////////////////////////////////////////////////
/// @brief Largest target batch checked for repeats by pairwise search, without allocating a hash set.
////////////////////////////////////////////////////////////
static constexpr std::size_t SIMULATOR_REPEATED_TARGET_SCAN_LIMIT = 8;

SimulatorBase::LocalizedChannel SimulatorBase::ResolveLocalizedChannel(
    const Noise& noise,
    const double strength,
    const std::size_t index) {
  const auto& [location, channelIndex] = noise.localization().GetEncodedLocalizedSchedule().at(index);
  const auto multiplier = noise.localization().GetEncodedLocalizedMultipliers().at(index);
  const auto physicalMetric = (noise.RelativePhysicalMetricValues() ? multiplier * strength : multiplier);
  AddQubits(QubitSet(location.qubits.begin(), location.qubits.end()));
  LocalizedChannel result{&noise.GetChannel(channelIndex)(), {}, 0.0};
  result.targets.reserve(location.qubits.size());
  for (const auto& coordinate : location.qubits) {
    result.targets.push_back(qubitCoordinateToID.at(coordinate));
  }
  result.infidelity =
      result.channel->ResolveChannelInfidelity(physicalMetric, result.targets.size(), noise.GetPhysicalMetric());
  return result;
}

std::uint64_t SimulatorBase::ReseedRandomEngine(
    std::mt19937& engine,
    const std::optional<std::uint64_t> requestedSeed) {
  std::uint64_t seed = 0;
  if (requestedSeed.has_value()) {
    seed = requestedSeed.value();
  } else {
    std::random_device randomDevice;
    const std::uint64_t low = static_cast<std::uint32_t>(randomDevice());
    const std::uint64_t high = static_cast<std::uint32_t>(randomDevice());
    seed = low | (high << 32);
  }

  std::seed_seq seedSequence{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)};
  engine.seed(seedSequence);
  return seed;
}

std::uint64_t SimulatorBase::GetCycleIndex() const {
  return cycleIndex;
}

void SimulatorBase::SetCycleIndex(const std::uint64_t newCycleIndex) {
  cycleIndex = newCycleIndex;
}

const std::map<std::uint64_t, QubitOutcomes>& SimulatorBase::GetMeasurementRegister() const {
  return measurementRegister;
}

void SimulatorBase::BeginConditionedMeasurements(std::vector<std::int8_t> measurementEigenvalues) {
  if (conditionedMeasurementsActive || postselectedMeasurementsActive) {
    throw std::logic_error("SimulatorBase::BeginConditionedMeasurements: a measurement session is already active.");
  }
  if (std::ranges::any_of(
          measurementEigenvalues, [](const std::int8_t eigenvalue) { return eigenvalue != -1 && eigenvalue != 1; })) {
    throw std::invalid_argument(
        "SimulatorBase::BeginConditionedMeasurements: measurement eigenvalues must be +1 or -1.");
  }
  conditionedMeasurementsActive = true;
  conditionedMeasurementOutcomes = std::move(measurementEigenvalues);
  conditionedMeasurementIndex = 0;
  conditionedMeasurementResults.clear();
}

std::vector<SimulatorBase::MeasurementResult> SimulatorBase::EndConditionedMeasurements() {
  if (!conditionedMeasurementsActive) {
    throw std::logic_error("SimulatorBase::EndConditionedMeasurements: no measurement session is active.");
  }
  conditionedMeasurementsActive = false;
  conditionedMeasurementOutcomes.clear();
  conditionedMeasurementIndex = 0;
  std::vector<MeasurementResult> results = std::move(conditionedMeasurementResults);
  conditionedMeasurementResults.clear();
  return results;
}

bool SimulatorBase::ConditionedMeasurementsActive() const {
  return conditionedMeasurementsActive || postselectedMeasurementsActive;
}

void SimulatorBase::BeginPostselectedMeasurements(const QubitOutcomes& requiredEigenvalues) {
  if (conditionedMeasurementsActive || postselectedMeasurementsActive) {
    throw std::logic_error("SimulatorBase::BeginPostselectedMeasurements: a measurement session is already active.");
  }
  for (const auto& [qubit, eigenvalue] : requiredEigenvalues) {
    (void)(qubit);
    if (eigenvalue != -1 && eigenvalue != 1) {
      throw std::invalid_argument("SimulatorBase::BeginPostselectedMeasurements: eigenvalues must be +1 or -1.");
    }
  }
  postselectedMeasurementEigenvalues = requiredEigenvalues;
  postselectedMeasurementProbability = 1.0;
  postselectedMeasurementsActive = true;
}

double SimulatorBase::EndPostselectedMeasurements() {
  if (!postselectedMeasurementsActive) {
    throw std::logic_error("SimulatorBase::EndPostselectedMeasurements: no postselection session is active.");
  }
  const double probability = postselectedMeasurementProbability;
  postselectedMeasurementsActive = false;
  postselectedMeasurementEigenvalues.clear();
  postselectedMeasurementProbability = 1.0;
  return probability;
}

SimulatorBase::MeasurementControl SimulatorBase::PrepareMeasurement(
    const double plusProbability,
    const double minusProbability,
    const std::uint64_t qubitID) {
  const auto ProbabilityIsValid = [](const double probability) {
    // Preserve non-finite validation even when the backend is built with fast-math.
    return (std::bit_cast<std::uint64_t>(probability) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL &&
        probability >= -MEASUREMENT_PROBABILITY_TOLERANCE && probability <= 1.0 + MEASUREMENT_PROBABILITY_TOLERANCE;
  };
  if (!ProbabilityIsValid(plusProbability) || !ProbabilityIsValid(minusProbability) ||
      std::abs((plusProbability + minusProbability) - 1.0) > MEASUREMENT_PROBABILITY_TOLERANCE) {
    throw std::runtime_error("SimulatorBase::PrepareMeasurement: invalid measurement probabilities.");
  }

  MeasurementControl control;
  control.resetMeasurement = (resetMeasurementDepth > 0);
  if (postselectedMeasurementsActive && !control.resetMeasurement && postselectedMeasurementProbability > 0.0) {
    const auto coordinate = qubitIDToCoordinate.find(qubitID);
    if (coordinate != qubitIDToCoordinate.end()) {
      const auto required = postselectedMeasurementEigenvalues.find(coordinate->second);
      if (required != postselectedMeasurementEigenvalues.end()) {
        const double probability = std::clamp((required->second > 0) ? plusProbability : minusProbability, 0.0, 1.0);
        if (probability <= MEASUREMENT_BRANCH_TOLERANCE) {
          postselectedMeasurementProbability = 0.0;
        } else {
          postselectedMeasurementProbability *= probability;
          control.forcedMeasurementEigenvalue = required->second;
        }
      }
    }
    return control;
  }
  const bool random =
      (plusProbability > MEASUREMENT_BRANCH_TOLERANCE && minusProbability > MEASUREMENT_BRANCH_TOLERANCE);
  if (!conditionedMeasurementsActive || !random) {
    return control;
  }

  control.branchDecisionIndex = conditionedMeasurementIndex;
  if (conditionedMeasurementIndex < conditionedMeasurementOutcomes.size()) {
    control.forcedMeasurementEigenvalue = conditionedMeasurementOutcomes[conditionedMeasurementIndex];
  }
  ++conditionedMeasurementIndex;
  return control;
}

std::int8_t SimulatorBase::CompleteMeasurement(
    const MeasurementControl& control,
    const std::int8_t measurementEigenvalue,
    const double plusProbability,
    const double minusProbability,
    const std::uint64_t target,
    const char basis) {
  const bool random =
      (plusProbability > MEASUREMENT_BRANCH_TOLERANCE && minusProbability > MEASUREMENT_BRANCH_TOLERANCE);
  if (measurementEigenvalue != -1 && measurementEigenvalue != 1) {
    throw std::invalid_argument("SimulatorBase::CompleteMeasurement: measurement eigenvalue must be +1 or -1.");
  }
  if (control.forcedMeasurementEigenvalue.has_value() &&
      control.forcedMeasurementEigenvalue.value() != measurementEigenvalue) {
    throw std::logic_error("SimulatorBase::CompleteMeasurement: backend did not apply the requested outcome.");
  }

  if (conditionedMeasurementsActive) {
    conditionedMeasurementResults.push_back(
        {measurementEigenvalue,
         std::clamp(plusProbability, 0.0, 1.0),
         std::clamp(minusProbability, 0.0, 1.0),
         control.branchDecisionIndex,
         control.resetMeasurement,
         outcomeAnalysis ? std::optional<std::size_t>(outcomeAnalysis->outcomes.size() - 1) : std::nullopt});
  }

  const std::int8_t magnitude = (random ? 2 : 1);
  if (executionRecord) {
    executionRecord->measurements.push_back(
        {cycleIndex,
         qubitIDToCoordinate.at(target),
         basis,
         measurementEigenvalue,
         std::clamp((measurementEigenvalue > 0) ? plusProbability : minusProbability, 0.0, 1.0),
         control.forcedMeasurementEigenvalue.has_value(),
         control.resetMeasurement});
  }
  return measurementEigenvalue * magnitude;
}

void SimulatorBase::RecordExecution(const CircuitLayout& circuit) {
  executionRecord->endCycle = std::max(executionRecord->endCycle, cycleIndex + circuit.size());
  for (std::size_t cycle = 0; cycle < circuit.size(); ++cycle) {
    for (const auto& [label, targets] : circuit[cycle]) {
      executionRecord->operations.push_back({cycleIndex + cycle, label, targets, true, 0});
    }
  }
}

void SimulatorBase::RecordExecution(
    const PreparedCircuit& circuit,
    const SampledFaultConfiguration* faults,
    const Noise* noise,
    std::uint64_t firstNoiseCycle) {
  executionRecord->endCycle = std::max(executionRecord->endCycle, cycleIndex + circuit.cycles.size());
  for (std::size_t cycle = 0; cycle < circuit.cycles.size(); ++cycle) {
    if (noise) {
      RecordCycleNoise(cycleIndex + cycle, faults, *noise, firstNoiseCycle + cycle, false);
    }
    for (const auto& operations : circuit.cycles[cycle]) {
      for (const auto& operation : operations) {
        std::vector<QubitCoordinates> targets;
        for (const auto id : operation.qubits) {
          targets.push_back(qubitIDToCoordinate.at(id));
        }
        executionRecord->operations.push_back(
            {cycleIndex + cycle, operation.operation, std::move(targets), noise == nullptr, 0});
      }
    }
    if (noise) {
      RecordCycleNoise(cycleIndex + cycle, faults, *noise, firstNoiseCycle + cycle, true);
    }
  }
}

void SimulatorBase::RecordExecution(
    const std::span<const CircuitLayout> layouts,
    const SampledFaultConfiguration* faults,
    const Noise& noise,
    const std::uint64_t firstNoiseCycle) {
  std::size_t depth = 0;
  for (const auto& layout : layouts) {
    depth = std::max(depth, layout.size());
  }
  executionRecord->endCycle = std::max(executionRecord->endCycle, cycleIndex + depth);
  for (std::size_t cycle = 0; cycle < depth; ++cycle) {
    RecordCycleNoise(cycleIndex + cycle, faults, noise, firstNoiseCycle + cycle, false);
    for (const auto& layout : layouts) {
      if (cycle >= layout.size()) {
        continue;
      }
      for (const auto& [label, targets] : layout[cycle]) {
        executionRecord->operations.push_back({cycleIndex + cycle, label, targets, false, 0});
      }
    }
    RecordCycleNoise(cycleIndex + cycle, faults, noise, firstNoiseCycle + cycle, true);
  }
}

void SimulatorBase::RecordCycleNoise(
    const std::uint64_t cycle,
    const SampledFaultConfiguration* faults,
    const Noise& noise,
    const std::uint64_t noiseCycle,
    const bool after) {
  const auto& schedule = noise.localization().GetEncodedLocalizedSchedule();
  if (!faults) {
    const auto& indices = noise.localization().GetEncodedLocalizedScheduleIndices(noiseCycle);
    for (const auto index : (after ? indices.second : indices.first)) {
      const auto& [location, channelIndex] = schedule.at(index);
      executionRecord->operations.push_back(
          {cycle, noise.GetChannel(channelIndex)().GetChannelIdentifier(), location.qubits, false, after ? 1 : -1});
    }
    return;
  }
  const auto found = faults->find(noiseCycle);
  if (found == faults->end()) {
    return;
  }
  const auto& slot = (after ? found->second.second : found->second.first);
  const auto& labels = GetSerializedFaultOperationLabelTable();
  for (std::size_t i = 0; i < slot.first.size(); ++i) {
    const auto& location = schedule.at(slot.first[i]).first;
    executionRecord->operations.push_back(
        {cycle, labels.at(slot.second.at(i)), location.qubits, false, after ? 1 : -1});
  }
}

std::vector<QubitCoordinates> SimulatorBase::GetRegisteredQubits() const {
  std::vector<QubitCoordinates> coordinates(qubitIDToCoordinate.size());
  for (const auto& [id, coordinate] : qubitIDToCoordinate) {
    coordinates.at(id) = coordinate;
  }
  return coordinates;
}

std::uint64_t SimulatorBase::GetQubitID(const QubitCoordinates& qubit) {
  if (!qubitCoordinateToID.contains(qubit)) {
    const std::uint64_t newId = qubitCoordinateToID.size();
    qubitCoordinateToID[qubit] = newId;
    qubitIDToCoordinate[newId] = qubit;
    if (qubitIDToCoordinate.size() > GetNumQubits()) {
      AddQubits(qubitIDToCoordinate.size() - GetNumQubits());
    }
  }
  return qubitCoordinateToID.at(qubit);
}

void SimulatorBase::AddQubits(const QubitSet& qubits) {
  for (const auto& qubit : qubits) {
    if (!qubitCoordinateToID.contains(qubit)) {
      const std::uint64_t newId = qubitCoordinateToID.size();
      qubitCoordinateToID[qubit] = newId;
      qubitIDToCoordinate[newId] = qubit;
    }
  }
  if (qubitCoordinateToID.size() > GetNumQubits()) {
    AddQubits(qubitCoordinateToID.size() - GetNumQubits());
  }
}

void SimulatorBase::RegisterQubits(const std::vector<QubitCoordinates>& qubits) {
  QubitSet missing;
  for (const auto& qubit : qubits) {
    if (!qubitCoordinateToID.contains(qubit)) {
      missing.insert(qubit);
    }
  }
  if (qubitCoordinateToID.size() + missing.size() > GetNumQubits()) {
    throw std::invalid_argument("SimulatorBase::RegisterQubits: insufficient register capacity.");
  }
  for (const auto& qubit : qubits) {
    if (!qubitCoordinateToID.contains(qubit)) {
      const std::uint64_t id = qubitCoordinateToID.size();
      qubitCoordinateToID.emplace(qubit, id);
      qubitIDToCoordinate.emplace(id, qubit);
    }
  }
}

SimulatorBase::PreparedGateFunction SimulatorBase::ResolvePreparedGate(const std::string& operation) {
  if (operation == "I") {
    return &SimulatorBase::I;
  }
  if (operation == "H") {
    return &SimulatorBase::H;
  }
  if (operation == "S") {
    return &SimulatorBase::S;
  }
  if (operation == "St") {
    return &SimulatorBase::St;
  }
  if (operation == "SqrtX") {
    return &SimulatorBase::SqrtX;
  }
  if (operation == "SqrtXt") {
    return &SimulatorBase::SqrtXt;
  }
  if (operation == "X") {
    return &SimulatorBase::X;
  }
  if (operation == "Y") {
    return &SimulatorBase::Y;
  }
  if (operation == "Z") {
    return &SimulatorBase::Z;
  }
  if (operation == "V") {
    return &SimulatorBase::V;
  }
  if (operation == "W") {
    return &SimulatorBase::W;
  }
  if (operation == "HX") {
    return &SimulatorBase::HX;
  }
  if (operation == "HY") {
    return &SimulatorBase::HY;
  }
  if (operation == "HZ") {
    return &SimulatorBase::HZ;
  }
  if (operation == "VX") {
    return &SimulatorBase::VX;
  }
  if (operation == "VY") {
    return &SimulatorBase::VY;
  }
  if (operation == "VZ") {
    return &SimulatorBase::VZ;
  }
  if (operation == "WX") {
    return &SimulatorBase::WX;
  }
  if (operation == "WY") {
    return &SimulatorBase::WY;
  }
  if (operation == "WZ") {
    return &SimulatorBase::WZ;
  }
  if (operation == "HW") {
    return &SimulatorBase::HW;
  }
  if (operation == "HWX") {
    return &SimulatorBase::HWX;
  }
  if (operation == "HWY") {
    return &SimulatorBase::HWY;
  }
  if (operation == "HWZ") {
    return &SimulatorBase::HWZ;
  }
  if (operation == "HV") {
    return &SimulatorBase::HV;
  }
  if (operation == "HVX") {
    return &SimulatorBase::HVX;
  }
  if (operation == "HVY") {
    return &SimulatorBase::HVY;
  }
  if (operation == "HVZ") {
    return &SimulatorBase::HVZ;
  }
  if (operation == "CNOT") {
    return &SimulatorBase::CNOT;
  }
  if (operation == "CZ") {
    return &SimulatorBase::CZ;
  }
  if (operation == "CY") {
    return &SimulatorBase::CY;
  }
  if (operation == "XCY") {
    return &SimulatorBase::XCY;
  }
  if (operation == "SWAP") {
    return &SimulatorBase::SWAP;
  }
  if (operation == "CX") {
    return &SimulatorBase::CNOT;
  }
  return nullptr;
}

std::shared_ptr<SimulatorBase::PreparedCircuit> SimulatorBase::CreatePreparedCircuit() const {
  return std::make_shared<PreparedCircuit>();
}

void SimulatorBase::PrepareBackendOperation(PreparedCircuit& circuit, const PreparedOperation& operation) const {
  (void)circuit;
  (void)operation;
}

std::shared_ptr<const SimulatorBase::PreparedCircuit> SimulatorBase::PrepareCircuit(
    const CircuitLayout& circuitLayout) const {
  return PrepareCircuitLayouts({&circuitLayout});
}

std::shared_ptr<const SimulatorBase::PreparedCircuit> SimulatorBase::PrepareCircuit(
    const std::vector<CircuitLayout>& circuitLayouts) const {
  std::vector<const CircuitLayout*> layouts;
  layouts.reserve(circuitLayouts.size());
  for (const auto& layout : circuitLayouts) {
    layouts.push_back(&layout);
  }
  return PrepareCircuitLayouts(layouts);
}

std::shared_ptr<const SimulatorBase::PreparedCircuit> SimulatorBase::PrepareCircuitLayouts(
    const std::vector<const CircuitLayout*>& layouts) const {
  auto prepared = CreatePreparedCircuit();
  prepared->backend = std::type_index(typeid(*this));
  std::size_t depth = 0;
  for (const auto* layout : layouts) {
    depth = std::max(depth, layout->size());
  }
  prepared->cycles.resize(depth);
  std::map<std::uint64_t, QubitCoordinates> required;
  std::size_t operationIndex = 0;
  for (std::size_t cycle = 0; cycle < depth; ++cycle) {
    for (const auto* layout : layouts) {
      if (cycle >= layout->size()) {
        continue;
      }
      auto& operations = prepared->cycles[cycle].emplace_back();
      for (const auto& [label, coordinates] : (*layout)[cycle]) {
        PreparedOperation operation{label, {}, ResolvePreparedGate(label), operationIndex++};
        operation.qubits.reserve(coordinates.size());
        for (const auto& coordinate : coordinates) {
          const auto found = qubitCoordinateToID.find(coordinate);
          if (found == qubitCoordinateToID.end() || found->second >= GetNumQubits()) {
            throw std::invalid_argument("SimulatorBase::PrepareCircuit: unregistered or out-of-range coordinate.");
          }
          operation.qubits.push_back(found->second);
          required.emplace(found->second, coordinate);
        }
        const bool paired =
            (label == "CNOT" || label == "CX" || label == "CZ" || label == "CY" || label == "XCY" || label == "SWAP");
        if (paired && operation.qubits.size() % 2 != 0) {
          throw std::invalid_argument("SimulatorBase::PrepareCircuit: paired gate requires an even target count.");
        }
        if (paired) {
          for (std::size_t i = 0; i < operation.qubits.size(); i += 2) {
            if (operation.qubits[i] == operation.qubits[i + 1]) {
              throw std::invalid_argument("SimulatorBase::PrepareCircuit: pair targets must be distinct.");
            }
          }
        }
        PrepareBackendOperation(*prepared, operation);
        operations.push_back(std::move(operation));
      }
    }
  }
  for (const auto& [id, coordinate] : required) {
    prepared->mapping.emplace_back(coordinate, id);
  }
  return prepared;
}

void SimulatorBase::ValidatePreparedCircuit(const PreparedCircuit& circuit) const {
  if (circuit.backend != std::type_index(typeid(*this))) {
    throw std::invalid_argument("SimulatorBase::Evolve: incompatible prepared circuit backend.");
  }
  for (const auto& [coordinate, id] : circuit.mapping) {
    const auto found = qubitCoordinateToID.find(coordinate);
    if (id >= GetNumQubits() || found == qubitCoordinateToID.end() || found->second != id) {
      throw std::invalid_argument("SimulatorBase::Evolve: incompatible prepared circuit qubit mapping.");
    }
  }
}

std::size_t SimulatorBase::PreparedCircuitDepth(const PreparedCircuit& circuit) {
  return circuit.cycles.size();
}

void SimulatorBase::ApplyPreparedOperation(
    const PreparedCircuit& circuit,
    const PreparedOperation& operation,
    std::unordered_map<std::uint64_t, std::int8_t>& measurements) {
  (void)circuit;
  if (operation.qubits.empty()) {
    return;
  }
  if (operation.gate != nullptr) {
    (this->*operation.gate)(operation.qubits);
  } else {
    ApplyOperation(operation.operation, operation.qubits, measurements);
  }
}

void SimulatorBase::ApplyPreparedCycle(const PreparedCircuit& circuit, std::size_t index) {
  for (const auto& operations : circuit.cycles[index]) {
    std::unordered_map<std::uint64_t, std::int8_t> measurements;
    for (const auto& operation : operations) {
      ApplyPreparedOperation(circuit, operation, measurements);
    }
    for (const auto& [qubit, outcome] : measurements) {
      measurementRegister[cycleIndex][qubitIDToCoordinate.at(qubit)] = outcome;
      if (outcomeAnalysis) {
        outcomeAnalysis->registered[cycleIndex][qubit] = outcomeAnalysis->latest.at(qubit).value();
      }
    }
  }
}

void SimulatorBase::Evolve(const PreparedCircuit& circuit) {
  ValidatePreparedCircuit(circuit);
  if (executionRecord) {
    RecordExecution(circuit);
  }
  for (std::size_t i = 0; i < circuit.cycles.size(); ++i) {
    ApplyPreparedCycle(circuit, i);
    ++cycleIndex;
  }
}

void SimulatorBase::Evolve(const CircuitLayout& circuitLayout) {
  if (executionRecord) {
    RecordExecution(circuitLayout);
  }
  for (const auto& instructionCycle : circuitLayout) {
    ApplyInstructionCycle(instructionCycle);
    cycleIndex++;
  }
}

void SimulatorBase::Evolve(const std::vector<CircuitLayout>& instructionCycleCircuits) {
  std::size_t maxDepth = 0;
  for (const auto& instructionCycleCircuit : instructionCycleCircuits) {
    maxDepth = std::max(maxDepth, instructionCycleCircuit.size());
  }

  if (executionRecord) {
    executionRecord->endCycle = std::max(executionRecord->endCycle, cycleIndex + maxDepth);
    for (std::size_t cycle = 0; cycle < maxDepth; ++cycle) {
      for (const auto& layout : instructionCycleCircuits) {
        if (cycle >= layout.size()) {
          continue;
        }
        for (const auto& [label, targets] : layout[cycle]) {
          executionRecord->operations.push_back({cycleIndex + cycle, label, targets, true, 0});
        }
      }
    }
  }

  for (std::size_t i = 0; i < maxDepth; i++) {
    for (const auto& instructionCycleCircuit : instructionCycleCircuits) {
      if (i >= instructionCycleCircuit.size()) {
        continue;
      }
      ApplyInstructionCycle(instructionCycleCircuit[i]);
    }
    cycleIndex++;
  }
}

void SimulatorBase::ApplyInstructionCycle(const InstructionCycle& instructionCycle) {
  std::unordered_map<std::uint64_t, std::int8_t> cycleMeasurementRegister;
  for (const auto& [operation, qubits] : instructionCycle) {
    std::vector<std::uint64_t> qubitIDs;
    qubitIDs.reserve(qubits.size());
    for (const auto& qubit : qubits) {
      qubitIDs.push_back(GetQubitID(qubit));
    }
    ApplyOperation(operation, qubitIDs, cycleMeasurementRegister);
  }

  for (const auto& [qubitID, measurementOutcome] : cycleMeasurementRegister) {
    measurementRegister[cycleIndex][qubitIDToCoordinate.at(qubitID)] = measurementOutcome;
    if (outcomeAnalysis) {
      outcomeAnalysis->registered[cycleIndex][qubitID] = outcomeAnalysis->latest.at(qubitID).value();
    }
  }
}

void SimulatorBase::ApplyTemplatedOperation(
    const CircuitLayout& templateCircuit,
    const std::uint16_t numQubits,
    const std::vector<std::uint64_t>& qubits,
    std::unordered_map<std::uint64_t, std::int8_t>& localMeasurementRegister) {
  if (numQubits == 0) {
    throw std::invalid_argument("SimulatorBase::ApplyTemplatedOperation: numQubits must be positive.");
  }
  if (qubits.size() % numQubits != 0) {
    throw std::invalid_argument(
        "SimulatorBase::ApplyTemplatedOperation: qubit count " + std::to_string(qubits.size()) +
        " is not divisible by numQubits " + std::to_string(numQubits));
  }

  for (std::size_t groupStart = 0; groupStart < qubits.size(); groupStart += numQubits) {
    for (const auto& templateInstructionCycle : templateCircuit) {
      for (const auto& [innerOperation, templateTargets] : templateInstructionCycle) {
        std::vector<std::uint64_t> mappedQubitIDs;
        mappedQubitIDs.reserve(templateTargets.size());
        for (const auto& templateQubit : templateTargets) {
          mappedQubitIDs.push_back(qubits[groupStart + templateQubit.at(0)]);
        }
        ApplyOperation(innerOperation, mappedQubitIDs, localMeasurementRegister);
      }
    }
  }
}

void SimulatorBase::ApplyOperation(
    const std::string& operation,
    const std::vector<std::uint64_t>& qubits,
    std::unordered_map<std::uint64_t, std::int8_t>& localMeasurementRegister) {
  std::vector<std::int8_t> measurements;

  if (qubits.empty()) {
    return;
  }

  for (const auto& qubit : qubits) {
    if (qubit >= GetNumQubits()) {
      throw std::invalid_argument("SimulatorBase::ApplyOperation: qubit index out of range: " + std::to_string(qubit));
    }
  }

  if (operation == "I") {
    I(qubits);
  } else if (operation == "H") {
    H(qubits);
  } else if (operation == "S") {
    S(qubits);
  } else if (operation == "St") {
    St(qubits);
  } else if (operation == "SqrtX") {
    SqrtX(qubits);
  } else if (operation == "SqrtXt") {
    SqrtXt(qubits);
  } else if (operation == "X") {
    X(qubits);
  } else if (operation == "Y") {
    Y(qubits);
  } else if (operation == "Z") {
    Z(qubits);
  } else if (operation == "RX") {
    RX(qubits);
  } else if (operation == "RY") {
    RY(qubits);
  } else if (operation == "RZ") {
    RZ(qubits);
  } else if (operation == "R_X") {
    R_X(qubits);
  } else if (operation == "R_Y") {
    R_Y(qubits);
  } else if (operation == "R_Z") {
    R_Z(qubits);
  } else if (operation == "V") {
    V(qubits);
  } else if (operation == "W") {
    W(qubits);
  } else if (operation == "HX") {
    HX(qubits);
  } else if (operation == "HY") {
    HY(qubits);
  } else if (operation == "HZ") {
    HZ(qubits);
  } else if (operation == "VX") {
    VX(qubits);
  } else if (operation == "VY") {
    VY(qubits);
  } else if (operation == "VZ") {
    VZ(qubits);
  } else if (operation == "WX") {
    WX(qubits);
  } else if (operation == "WY") {
    WY(qubits);
  } else if (operation == "WZ") {
    WZ(qubits);
  } else if (operation == "HW") {
    HW(qubits);
  } else if (operation == "HWX") {
    HWX(qubits);
  } else if (operation == "HWY") {
    HWY(qubits);
  } else if (operation == "HWZ") {
    HWZ(qubits);
  } else if (operation == "HV") {
    HV(qubits);
  } else if (operation == "HVX") {
    HVX(qubits);
  } else if (operation == "HVY") {
    HVY(qubits);
  } else if (operation == "HVZ") {
    HVZ(qubits);
  } else if (operation == "CNOT" || operation == "CX") {
    CNOT(qubits);
  } else if (operation == "CZ") {
    CZ(qubits);
  } else if (operation == "CY") {
    CY(qubits);
  } else if (operation == "XCY") {
    XCY(qubits);
  } else if (operation == "SWAP") {
    SWAP(qubits);
  } else if (operation == "MZ") {
    measurements = MZ(qubits);
  } else if (operation == "MX") {
    measurements = MX(qubits);
  } else if (operation == "MY") {
    measurements = MY(qubits);
  } else if (
      operation.size() == 5 && operation[0] == 'R' && operation[1] == 'G' && operation[2] == 'H' &&
      operation[3] == 'Z') {
    const std::uint16_t n = static_cast<std::uint16_t>(operation.back() - '0');
    ApplyTemplatedOperation(GetGhzCircuitLayout(n), n, qubits, localMeasurementRegister);
  } else {
    const auto& twoQubitStabilizerCircuits = GetStabilizerChannelCircuitLayouts(2);
    if (twoQubitStabilizerCircuits.contains(operation)) {
      ApplyTemplatedOperation(twoQubitStabilizerCircuits.at(operation), 2, qubits, localMeasurementRegister);
    } else {
      throw std::invalid_argument("SimulatorBase::ApplyOperation: invalid gate name: " + operation);
    }
  }

  for (std::size_t i = 0; i < measurements.size(); ++i) {
    localMeasurementRegister[qubits[i]] = measurements[i];
  }
}

void SimulatorBase::CZ(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 2, [this](const auto& occurrence) { CZ(occurrence); })) {
    return;
  }
  std::vector<std::uint64_t> targets;
  targets.reserve(qubits.size() / 2);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    targets.push_back(qubits[i + 1]);
  }
  H(targets);
  CNOT(qubits);
  H(targets);
}

void SimulatorBase::CY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 2, [this](const auto& occurrence) { CY(occurrence); })) {
    return;
  }
  std::vector<std::uint64_t> targets;
  targets.reserve(qubits.size() / 2);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    targets.push_back(qubits[i + 1]);
  }
  St(targets);
  CNOT(qubits);
  S(targets);
}

void SimulatorBase::XCY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 2, [this](const auto& occurrence) { XCY(occurrence); })) {
    return;
  }
  std::vector<std::uint64_t> controls;
  std::vector<std::uint64_t> targets;
  controls.reserve(qubits.size() / 2);
  targets.reserve(qubits.size() / 2);
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    controls.push_back(qubits[i]);
    targets.push_back(qubits[i + 1]);
  }
  H(controls);
  St(targets);
  CNOT(qubits);
  S(targets);
  H(controls);
}

void SimulatorBase::SWAP(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 2, [this](const auto& occurrence) { SWAP(occurrence); })) {
    return;
  }
  std::vector<std::uint64_t> reversedControlTargets;
  reversedControlTargets.reserve(qubits.size());
  for (std::size_t i = 0; i < qubits.size(); i += 2) {
    reversedControlTargets.push_back(qubits[i + 1]);
    reversedControlTargets.push_back(qubits[i]);
  }
  CNOT(qubits);
  CNOT(reversedControlTargets);
  CNOT(qubits);
}

void SimulatorBase::Z(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { Z(occurrence); })) {
    return;
  }
  S(qubits);
  S(qubits);
}

void SimulatorBase::X(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { X(occurrence); })) {
    return;
  }
  H(qubits);
  Z(qubits);
  H(qubits);
}

void SimulatorBase::Y(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { Y(occurrence); })) {
    return;
  }
  X(qubits);
  Z(qubits);
}

std::vector<std::int8_t> SimulatorBase::MX(const std::vector<std::uint64_t>& qubits) {
  std::vector<std::int8_t> sequential;
  if (ApplySequentiallyIfOverlapping(
          qubits, 1, [this, &sequential](const auto& occurrence) { sequential.push_back(MX(occurrence).front()); })) {
    return sequential;
  }
  H(qubits);
  const auto firstMeasurement = (executionRecord ? executionRecord->measurements.size() : 0);
  std::vector<std::int8_t> out = MZ(qubits);
  if (executionRecord) {
    for (std::size_t i = firstMeasurement; i < executionRecord->measurements.size(); ++i) {
      executionRecord->measurements[i].basis = 'X';
    }
  }
  H(qubits);
  return out;
}

std::vector<std::int8_t> SimulatorBase::MY(const std::vector<std::uint64_t>& qubits) {
  std::vector<std::int8_t> sequential;
  if (ApplySequentiallyIfOverlapping(
          qubits, 1, [this, &sequential](const auto& occurrence) { sequential.push_back(MY(occurrence).front()); })) {
    return sequential;
  }
  St(qubits);
  H(qubits);
  const auto firstMeasurement = (executionRecord ? executionRecord->measurements.size() : 0);
  std::vector<std::int8_t> out = MZ(qubits);
  if (executionRecord) {
    for (std::size_t i = firstMeasurement; i < executionRecord->measurements.size(); ++i) {
      executionRecord->measurements[i].basis = 'Y';
    }
  }
  H(qubits);
  S(qubits);
  return out;
}

void SimulatorBase::RZ(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { RZ(occurrence); })) {
    return;
  }
  ++resetMeasurementDepth;
  std::vector<std::int8_t> outcomes;
  try {
    outcomes = MZ(qubits);
  } catch (...) {
    --resetMeasurementDepth;
    throw;
  }
  --resetMeasurementDepth;
  for (std::size_t i = 0; i < outcomes.size(); i++) {
    if (outcomes[i] < 0) {
      X({qubits[i]});
    }
  }
}

void SimulatorBase::R_Z(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { R_Z(occurrence); })) {
    return;
  }
  RZ(qubits);
  X(qubits);
}

void SimulatorBase::RX(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { RX(occurrence); })) {
    return;
  }
  RZ(qubits);
  H(qubits);
}

void SimulatorBase::R_X(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { R_X(occurrence); })) {
    return;
  }
  RX(qubits);
  Z(qubits);
}

void SimulatorBase::RY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { RY(occurrence); })) {
    return;
  }
  RZ(qubits);
  H(qubits);
  S(qubits);
}

void SimulatorBase::R_Y(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { R_Y(occurrence); })) {
    return;
  }
  RY(qubits);
  Z(qubits);
}

void SimulatorBase::St(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { St(occurrence); })) {
    return;
  }
  S(qubits);
  S(qubits);
  S(qubits);
}

void SimulatorBase::SqrtX(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { SqrtX(occurrence); })) {
    return;
  }
  H(qubits);
  S(qubits);
  H(qubits);
}

void SimulatorBase::SqrtXt(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { SqrtXt(occurrence); })) {
    return;
  }
  H(qubits);
  St(qubits);
  H(qubits);
}

void SimulatorBase::V(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { V(occurrence); })) {
    return;
  }
  H(qubits);
  St(qubits);
}

void SimulatorBase::W(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { W(occurrence); })) {
    return;
  }
  V(qubits);
  V(qubits);
}

void SimulatorBase::VX(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { VX(occurrence); })) {
    return;
  }
  X(qubits);
  V(qubits);
}

void SimulatorBase::VY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { VY(occurrence); })) {
    return;
  }
  Y(qubits);
  V(qubits);
}

void SimulatorBase::VZ(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { VZ(occurrence); })) {
    return;
  }
  Z(qubits);
  V(qubits);
}

void SimulatorBase::WX(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { WX(occurrence); })) {
    return;
  }
  X(qubits);
  W(qubits);
}

void SimulatorBase::WY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { WY(occurrence); })) {
    return;
  }
  Y(qubits);
  W(qubits);
}

void SimulatorBase::WZ(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { WZ(occurrence); })) {
    return;
  }
  Z(qubits);
  W(qubits);
}

void SimulatorBase::HX(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HX(occurrence); })) {
    return;
  }
  X(qubits);
  H(qubits);
}

void SimulatorBase::HY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HY(occurrence); })) {
    return;
  }
  Y(qubits);
  H(qubits);
}

void SimulatorBase::HZ(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HZ(occurrence); })) {
    return;
  }
  Z(qubits);
  H(qubits);
}

void SimulatorBase::HV(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HV(occurrence); })) {
    return;
  }
  V(qubits);
  H(qubits);
}

void SimulatorBase::HVX(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HVX(occurrence); })) {
    return;
  }
  X(qubits);
  V(qubits);
  H(qubits);
}

void SimulatorBase::HVY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HVY(occurrence); })) {
    return;
  }
  Y(qubits);
  V(qubits);
  H(qubits);
}

void SimulatorBase::HVZ(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HVZ(occurrence); })) {
    return;
  }
  Z(qubits);
  V(qubits);
  H(qubits);
}

void SimulatorBase::HW(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HW(occurrence); })) {
    return;
  }
  W(qubits);
  H(qubits);
}

void SimulatorBase::HWX(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HWX(occurrence); })) {
    return;
  }
  X(qubits);
  W(qubits);
  H(qubits);
}

void SimulatorBase::HWY(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HWY(occurrence); })) {
    return;
  }
  Y(qubits);
  W(qubits);
  H(qubits);
}

void SimulatorBase::HWZ(const std::vector<std::uint64_t>& qubits) {
  if (ApplySequentiallyIfOverlapping(qubits, 1, [this](const auto& occurrence) { HWZ(occurrence); })) {
    return;
  }
  Z(qubits);
  W(qubits);
  H(qubits);
}

void SimulatorBase::I(const std::vector<std::uint64_t>& qubits) {
  (void)qubits;
}

void SimulatorBase::SetExecutionRecord(ExecutionRecord* record) {
  if (record && record->operations.empty() && record->measurements.empty() && record->endCycle == 0) {
    record->firstCycle = cycleIndex;
    record->endCycle = cycleIndex;
  }
  executionRecord = record;
}

bool SimulatorBase::ExecutionRecordingActive() const {
  return executionRecord != nullptr;
}

bool SimulatorBase::MeasurementResult::IsRandom() const {
  return branchDecisionIndex.has_value();
}

bool HasRepeatedOperationTargets(const std::vector<std::uint64_t>& targets) {
  if (targets.size() <= SIMULATOR_REPEATED_TARGET_SCAN_LIMIT) {
    for (auto it = targets.begin(); it != targets.end(); ++it) {
      if (std::find(targets.begin(), it, *it) != it) {
        return true;
      }
    }
    return false;
  }
  std::unordered_set<std::uint64_t> seen;
  seen.reserve(targets.size());
  for (const auto target : targets) {
    if (!seen.insert(target).second) {
      return true;
    }
  }
  return false;
}

void ValidateOperationPairs(const std::vector<std::uint64_t>& targets) {
  if (targets.size() % 2 != 0) {
    throw std::invalid_argument("ValidateOperationPairs: paired operation requires an even target count.");
  }
  for (std::size_t i = 0; i < targets.size(); i += 2) {
    if (targets[i] == targets[i + 1]) {
      throw std::invalid_argument("ValidateOperationPairs: pair targets must be distinct.");
    }
  }
}
