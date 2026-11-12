////////////////////////////////////////////////////////////
/// @file EncodingBase.cpp
/// @brief Implementation of the EncodingBase class for quantum error correction encodings.
///
/// This file contains the implementation of the EncodingBase class member functions.
/// The class serves as an abstract base class for various types of quantum encodings
/// used in simulation, including full error-correcting codes and mitigation-oriented schemes.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "EncodingBase.hpp"

#include <Simulation/Noise/Noise.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

void EncodingBase::SetMaximumAttemptsPerTrial(std::size_t attempts) {
  if (attempts == 0) {
    throw std::invalid_argument("EncodingBase: MaxAttemptsPerTrial must be positive.");
  }
  maximumAttemptsPerTrial = attempts;
}

std::size_t EncodingBase::GetMaximumAttemptsPerTrial() {
  return maximumAttemptsPerTrial;
}

std::uint64_t EncodingBase::GenerateTrialSeed() {
  std::random_device entropy;
  std::seed_seq seed{entropy(), entropy(), entropy(), entropy()};
  std::mt19937_64 generator(seed);
  return generator();
}

void EncodingBase::SaveReplaySetup(const std::filesystem::path& directory, const std::string& circuitIdentifier) const {
  const nlohmann::json setup = {
      {"circuit", logicalCircuit},
      {"configurations", circuitConfigurations},
      {"noisyInitialization", noisyInitalization},
      {"noisyObservables", noisyObservables},
      {"declaredWidth", replayDeclaredWidth.value_or(0)},
      {"encodedCircuit", encodedCircuit}};
  const auto file = directory / "setup.json";
  if (std::filesystem::exists(file)) {
    if (!ReplaySetupMatches(directory, circuitIdentifier)) {
      throw std::runtime_error("Cannot append trials with a different replay setup: " + file.string());
    }
    return;
  }
  std::filesystem::create_directories(directory);
  SaveReplayChecks(directory);
  WriteFileAtomically(file, [&](std::ostream& output) { output << setup.dump() << '\n'; });
}

bool EncodingBase::ReplaySetupMatches(const std::filesystem::path& directory, const std::string& circuitIdentifier)
    const {
  const auto file = directory / "setup.json";
  if (!std::filesystem::exists(file)) {
    return true;
  }
  std::ifstream input(file);
  const auto saved = nlohmann::json::parse(input, nullptr, false);
  if (saved.is_discarded()) {
    return false;
  }
  const auto ContextsOfCircuit = [&circuitIdentifier](const CircuitConfigurationMap& configurations) {
    std::set<std::pair<PauliEigenstate, PauliOperator>> contexts;
    for (const auto& [initialization, rows] : configurations) {
      for (const auto& [observable, rowCircuitIdentifier] : rows) {
        if (rowCircuitIdentifier == circuitIdentifier) {
          contexts.emplace(initialization, observable);
        }
      }
    }
    return contexts;
  };
  try {
    // Other circuits' contexts are not compared: a composite run saves its whole context list in each component's
    // folder, which other composites and standalone runs share.
    if (saved.at("circuit").get<CircuitLayout>() != logicalCircuit ||
        saved.at("encodedCircuit").get<decltype(encodedCircuit)>() != encodedCircuit ||
        saved.at("noisyInitialization") != noisyInitalization || saved.at("noisyObservables") != noisyObservables ||
        saved.at("declaredWidth") != replayDeclaredWidth.value_or(0) ||
        ContextsOfCircuit(saved.at("configurations").get<decltype(circuitConfigurations)>()) !=
            ContextsOfCircuit(circuitConfigurations)) {
      return false;
    }
  } catch (const std::exception&) {
    // Missing fields or values that no longer convert mean the saved setup is damaged.
    return false;
  }
  // Check serialization is deterministic, so equal checks give equal bytes.
  std::random_device random;
  std::ostringstream probeName;
  probeName << ".checks-probe-" << std::hex << random() << random();
  const auto probe = directory / probeName.str();
  std::filesystem::create_directory(probe);
  bool checksMatch = true;
  try {
    SaveReplayChecks(probe);
    for (const auto& entry : std::filesystem::directory_iterator(probe)) {
      std::ifstream current(entry.path(), std::ios::binary);
      std::ifstream stored(directory / entry.path().filename(), std::ios::binary);
      const std::string currentBytes{std::istreambuf_iterator<char>(current), std::istreambuf_iterator<char>()};
      const std::string storedBytes{std::istreambuf_iterator<char>(stored), std::istreambuf_iterator<char>()};
      if (!stored.is_open() || stored.bad() || storedBytes != currentBytes) {
        checksMatch = false;
        break;
      }
    }
  } catch (...) {
    std::error_code removalError;
    std::filesystem::remove_all(probe, removalError);
    throw;
  }
  std::filesystem::remove_all(probe);
  return checksMatch;
}

void EncodingBase::LoadReplaySetup(
    const std::filesystem::path& directory,
    Noise& noise,
    const std::string& simulatorIdentifier) {
  std::ifstream input(directory / "setup.json");
  if (!input) {
    throw std::runtime_error("Missing saved replay setup: " + directory.string());
  }
  const auto setup = nlohmann::json::parse(input, nullptr, false);
  CircuitLayout layout;
  decltype(circuitConfigurations) contexts;
  decltype(encodedCircuit) savedEncodedCircuit;
  std::uint64_t width = 0;
  bool savedNoisyInitialization = false;
  bool savedNoisyObservables = false;
  try {
    layout = setup.at("circuit").get<CircuitLayout>();
    contexts = setup.at("configurations").get<decltype(circuitConfigurations)>();
    savedEncodedCircuit = setup.at("encodedCircuit").get<decltype(encodedCircuit)>();
    width = setup.at("declaredWidth").get<std::uint64_t>();
    savedNoisyInitialization = setup.at("noisyInitialization").get<bool>();
    savedNoisyObservables = setup.at("noisyObservables").get<bool>();
  } catch (const nlohmann::json::exception& error) {
    throw std::runtime_error("Damaged saved replay setup in " + directory.string() + ": " + error.what());
  }
  LoadReplayChecks(directory);
  Initialize(
      {{"Replay", layout}},
      contexts,
      noise,
      savedNoisyInitialization,
      savedNoisyObservables,
      simulatorIdentifier,
      width ? std::optional<std::uint64_t>(width) : std::nullopt);
  if (savedEncodedCircuit != encodedCircuit) {
    throw std::runtime_error("Saved replay circuit does not match this implementation.");
  }
}

CircuitExecutionTrace EncodingBase::ReplayTrial(
    const std::string& circuitConfig,
    const TrialData& trial,
    Noise& noise,
    Decoding& decoding,
    const std::string& simulatorIdentifier) {
  if (trial.trialFaultConfiguration.size() > 1) {
    throw std::invalid_argument("Replay requires one execution per trial record.");
  }
  const SampledFaultConfiguration empty;
  if (!trial.trialFaultConfiguration.empty()) {
    noise.localization().ValidateFaultConfiguration(trial.trialFaultConfiguration.front(), noise);
  }
  return TraceFaultConfiguration(
      circuitConfig,
      trial.trialFaultConfiguration.empty() ? empty : trial.trialFaultConfiguration.front(),
      noise,
      decoding,
      simulatorIdentifier,
      trial.randomSeed);
}

CircuitExecutionTrace EncodingBase::InitializeCircuitTrace(
    const std::string& circuitConfig,
    const SampledFaultConfiguration& faults,
    const std::string& simulatorIdentifier,
    std::optional<std::uint64_t> seed) const {
  if (uninitialized) {
    throw std::runtime_error("Circuit diagnostics require an initialized encoding.");
  }
  if (simulatorIdentifier != "StabilizerState" && !faults.empty()) {
    throw std::invalid_argument("Direct-channel replay cannot contain sampled faults.");
  }
  std::size_t matches = 0;
  for (const auto& [initialization, observables] : circuitConfigurations) {
    (void)initialization;
    for (const auto& [observable, identifier] : observables) {
      (void)observable;
      if (identifier == circuitConfig) {
        ++matches;
      }
    }
  }
  if (matches != 1) {
    throw std::invalid_argument("Circuit diagnostic context must resolve exactly once: " + circuitConfig);
  }
  CircuitExecutionTrace trace;
  trace.circuitConfig = circuitConfig;
  trace.faults = faults;
  trace.seed = (seed ? *seed : GenerateTrialSeed());
  return trace;
}

CircuitExecutionTrace EncodingBase::TraceFaultConfiguration(
    const std::string&,
    const SampledFaultConfiguration&,
    Noise&,
    Decoding&,
    const std::string&,
    std::optional<std::uint64_t>) {
  throw std::runtime_error("This encoding does not implement fixed-fault diagnostic execution.");
}

CircuitDiagramDescription EncodingBase::DescribeCircuit(
    const std::string& circuitConfig,
    Noise& noise,
    const std::string& simulatorIdentifier) const {
  (void)InitializeCircuitTrace(circuitConfig, {}, simulatorIdentifier, std::nullopt);
  CircuitDiagramDescription description;
  description.circuitConfig = circuitConfig;
  description.encodingIdentifier = GetEncodingIdentifier();
  description.noiseIdentifier = noise.GetNoiseIdentifier();
  description.noisePlacementIdentifier = noise.GetNoisePlacementIdentifier();
  description.batches = encodedCircuit;
  description.noiseSites = BuildConceptualNoiseSites(noise);
  description.cachedPreparation = (!noisyInitalization);
  description.idealReadout = (!noisyObservables);
  std::set<QubitCoordinates> wires;
  for (const auto& batch : encodedCircuit) {
    for (const auto& layout : batch) {
      for (const auto& cycle : layout) {
        for (const auto& [label, targets] : cycle) {
          (void)label;
          wires.insert(targets.begin(), targets.end());
        }
      }
    }
  }
  for (const auto& [initialization, observables] : circuitConfigurations) {
    if (std::none_of(
            observables.begin(), observables.end(), [&](const auto& item) { return item.second == circuitConfig; })) {
      continue;
    }
    if (!noisyInitalization) {
      auto copy = Clone();
      SimulatorBase::ExecutionRecord preparation;
      copy->preparationRecord = &preparation;
      auto descriptionNoise = noise;
      (void)copy->EncodeState(initialization, descriptionNoise, simulatorIdentifier);
      const auto registered = encodedIdealInitalizationStates.at(initialization)().GetRegisteredQubits();
      wires.insert(registered.begin(), registered.end());
      for (const auto& operation : preparation.operations) {
        if (description.preparation.size() <= operation.cycle) {
          description.preparation.resize(operation.cycle + 1);
        }
        auto& targets = description.preparation[operation.cycle][operation.label];
        targets.insert(targets.end(), operation.qubits.begin(), operation.qubits.end());
        wires.insert(operation.qubits.begin(), operation.qubits.end());
      }
    }
    const auto& prepared = *preparedEncodedCircuits.at(initialization);
    wires.insert(prepared.coordinates.begin(), prepared.coordinates.end());
    if (!noisyObservables) {
      for (const auto& [observable, identifier] : observables) {
        if (identifier != circuitConfig) {
          continue;
        }
        const auto found = encodedIdealObservableCircuits.find({initialization, observable});
        if (found == encodedIdealObservableCircuits.end()) {
          continue;
        }
        for (const auto& batch : found->second) {
          const auto firstCycle = description.readout.size();
          description.readout.resize(firstCycle + MaxDepth(batch));
          for (const auto& layout : batch) {
            for (std::size_t cycle = 0; cycle < layout.size(); ++cycle) {
              for (const auto& [label, qubits] : layout[cycle]) {
                auto& targets = description.readout[firstCycle + cycle][label];
                targets.insert(targets.end(), qubits.begin(), qubits.end());
              }
            }
          }
        }
      }
    }
  }
  description.wires.assign(wires.begin(), wires.end());
  return description;
}

EncodingBase::EncodingBase(const std::string& encodingIdentifier) : encodingIdentifier(encodingIdentifier) {
}

void EncodingBase::Initialize(
    const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
    const CircuitConfigurationMap& initializationObservableConfigs,
    Noise& noise,
    bool noisyLogicalInitialization,
    bool noisyLogicalObservables,
    const std::string& simulatorIdentifier,
    std::optional<std::uint64_t> declaredLogicalQubitCount) {
  if (circuitLayouts.empty()) {
    throw std::invalid_argument("EncodingBase::Initialize: circuit layout map must not be empty.");
  }
  if (declaredLogicalQubitCount) {
    if (*declaredLogicalQubitCount == 0) {
      throw std::invalid_argument("EncodingBase::Initialize: declared width must be positive.");
    }
    for (const auto& [identifier, layout] : circuitLayouts) {
      (void)identifier;
      for (const auto& coordinate : GetQubitCoordinates(layout)) {
        if (coordinate.empty() || coordinate.size() > sizeof(std::uint64_t) / sizeof(std::uint16_t)) {
          throw std::invalid_argument("EncodingBase::Initialize: invalid flat register coordinate.");
        }
        const auto index = DecodeFlatQubitIndex(coordinate);
        if (index >= *declaredLogicalQubitCount || EncodeFlatQubitIndex(index) != coordinate) {
          throw std::invalid_argument("EncodingBase::Initialize: operation outside declared flat register.");
        }
      }
    }
  }
  if (initializationObservableConfigs.empty()) {
    throw std::invalid_argument(
        "EncodingBase::Initialize: initialization/observable configuration map must not be empty.");
  }

  replayDeclaredWidth = declaredLogicalQubitCount;
  noisyInitalization = noisyLogicalInitialization;
  noisyObservables = noisyLogicalObservables;
  circuitConfigurations.clear();
  encodedIdealInitalizationStates.clear();
  preparedEncodedCircuits.clear();
  encodedIdealObservableCircuits.clear();
  encodedCircuit.clear();
  logicalCircuit.clear();
  logicalQubits.clear();
  logicalQubitID.clear();
  logicalQubitCount = 0;
  encodedQubitCount = 0;

  circuitConfigurations = initializationObservableConfigs;
  logicalCircuit = circuitLayouts.begin()->second;
  auto logicalQubitSet = GetQubitCoordinates(logicalCircuit);
  if (declaredLogicalQubitCount) {
    logicalQubitSet.clear();
    for (std::uint64_t q = 0; q < *declaredLogicalQubitCount; ++q) {
      logicalQubitSet.insert(EncodeFlatQubitIndex(q));
    }
  }
  logicalQubits.clear();
  logicalQubitID.clear();
  logicalQubits.reserve(logicalQubitSet.size());
  logicalQubitID.reserve(logicalQubitSet.size());
  std::size_t logicalIndex = 0;
  for (const auto& logicalQubit : logicalQubitSet) {
    logicalQubits.push_back(logicalQubit);
    logicalQubitID.emplace(logicalQubit, logicalIndex++);
  }
  logicalQubitCount = logicalQubits.size();

  EncodeCircuits(noise, simulatorIdentifier);
  PrepareEncodedCircuits(simulatorIdentifier);
  uninitialized = false;
}

std::vector<const CircuitLayout*> EncodingBase::GetPreparationAuxiliaryCircuits() const {
  return {};
}

void EncodingBase::PrepareEncodedCircuits(const std::string& simulatorIdentifier) {
  const auto auxiliary = GetPreparationAuxiliaryCircuits();
  std::set<QubitCoordinates> coordinates;
  for (const auto& batch : encodedCircuit) {
    for (const auto& layout : batch) {
      const auto qubits = GetQubitCoordinates(layout);
      coordinates.insert(qubits.begin(), qubits.end());
    }
  }
  for (const auto* layout : auxiliary) {
    const auto qubits = GetQubitCoordinates(*layout);
    coordinates.insert(qubits.begin(), qubits.end());
  }
  const std::vector<QubitCoordinates> registrationOrder(coordinates.begin(), coordinates.end());
  std::shared_ptr<const PreparedEncodingCircuits> noisyPrepared;
  for (const auto& [initialization, observables] : circuitConfigurations) {
    (void)observables;
    if (noisyInitalization && noisyPrepared) {
      preparedEncodedCircuits.emplace(initialization, noisyPrepared);
      continue;
    }
    Simulator fresh;
    if (noisyInitalization) {
      fresh = Simulator(simulatorIdentifier, encodedQubitCount);
    }
    Simulator& templateState = (noisyInitalization ? fresh : encodedIdealInitalizationStates.at(initialization));
    templateState().RegisterQubits(registrationOrder);
    auto prepared = std::make_shared<PreparedEncodingCircuits>();
    if (noisyInitalization) {
      prepared->coordinates = registrationOrder;
    }
    prepared->batches.reserve(encodedCircuit.size());
    for (const auto& batch : encodedCircuit) {
      prepared->batches.push_back(templateState().PrepareCircuit(batch));
    }
    for (const auto* layout : auxiliary) {
      prepared->auxiliary.push_back(templateState().PrepareCircuit(*layout));
    }
    preparedEncodedCircuits.emplace(initialization, prepared);
    if (noisyInitalization) {
      noisyPrepared = prepared;
    }
  }
}

void EncodingBase::Setup(Noise& noise) {
  (void)(noise);
}

EncodingRunResult EncodingBase::Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier) {
  (void)(decoding);
  (void)(noise);
  (void)(simulatorIdentifier);
  if (uninitialized) {
    throw std::runtime_error("Encoding must be initialized before running");
  }
  return {};
}

void EncodingBase::EncodeCircuits(Noise& noise, const std::string& simulatorIdentifier) {
  Setup(noise);

  if (!noisyInitalization) {
    // Preparation may populate shared detector metadata. Keep its final context
    // independent of hash-table insertion order, including after JavaScript Object Notation (JSON) reload.
    std::vector<PauliEigenstate> initializations;
    for (const auto& [initState, obsConfigs] : circuitConfigurations) {
      (void)(obsConfigs);
      initializations.push_back(initState);
    }
    std::sort(initializations.begin(), initializations.end());
    for (const auto& initState : initializations) {
      if (!encodedIdealInitalizationStates.contains(initState)) {
        encodedIdealInitalizationStates.emplace(initState, EncodeState(initState, noise, simulatorIdentifier));
      }
    }
  }

  EncodeCircuit(noise);
}

const std::unordered_map<char, std::uint16_t>& EncodingBase::GetCodeDistances() const {
  ////////////////////////////////////////////////////////////
  /// @brief Stable empty distance map returned when the encoding advertises no code distances.
  ////////////////////////////////////////////////////////////
  static const std::unordered_map<char, std::uint16_t> empty;
  return empty;
}

const std::unordered_set<std::string>& EncodingBase::GetSupportedDecoderIdentifiers() const {
  return supportedDecoderIdentifiers;
}

bool EncodingBase::CheckDecoderSupport(const std::vector<std::string>& decoderIdentifiers) const {
  bool supportsNonNativeDecoder = false;
  for (const auto& decoderIdentifier : decoderIdentifiers) {
    const auto canonical = Decoding::ConstructDecoderIdentifier(decoderIdentifier);
    const auto [family, argument] = ParseParameterizedIdentifier(canonical);
    const bool isSupported = supportedDecoderIdentifiers.contains((family == "MWPM") ? family : canonical);
    if (canonical != NATIVE_DECODER_IDENTIFIER && isSupported) {
      supportsNonNativeDecoder = true;
    }
    if (!isSupported) {
      throw std::invalid_argument(
          "EncodingBase::CheckDecoderSupport: Unsupported decoder identifier: " + decoderIdentifier);
    }
  }
  return supportsNonNativeDecoder;
}

bool EncodingBase::DecoderPreservesCodeDistance(const std::string& decoderIdentifier) const {
  return distancePreservingDecoderIdentifiers.contains(Decoding::ConstructDecoderIdentifier(decoderIdentifier));
}

std::set<char> EncodingBase::GetRelevantErrorTypes(const Noise& noise, const std::string& circuitIdentifier) const {
  (void)noise;
  (void)circuitIdentifier;
  std::set<char> types;
  for (const auto& [type, distance] : GetCodeDistances()) {
    (void)distance;
    if (type == 'Y') {
      types.insert({'X', 'Z'});
    } else {
      types.insert(type);
    }
  }
  return types;
}

const std::vector<FaultEvent>& EncodingBase::GetFaultOutcomes(
    const Noise& noise,
    const std::string& circuitIdentifier,
    DecoderFaultModelMode mode) const {
  (void)(noise);
  (void)(circuitIdentifier);
  (void)mode;

  ////////////////////////////////////////////////////////////
  /// @brief Stable empty event collection returned by the base fault-outcome implementation.
  ////////////////////////////////////////////////////////////
  static const std::vector<FaultEvent> empty;
  return empty;
}

const CircuitLayout& EncodingBase::GetLogicalCircuit() const {
  return logicalCircuit;
}

const std::vector<QubitCoordinates>& EncodingBase::GetLogicalQubits() const {
  return logicalQubits;
}

std::size_t EncodingBase::GetLogicalQubitCount() const {
  return logicalQubitCount;
}

const std::vector<std::vector<CircuitLayout>>& EncodingBase::GetEncodedCircuit() const {
  return encodedCircuit;
}

std::uint64_t EncodingBase::GetEncodedQubitCount() const {
  return encodedQubitCount;
}

const CircuitConfigurationMap& EncodingBase::GetCircuitConfigurations() const {
  return circuitConfigurations;
}

std::string EncodingBase::GetEncodingIdentifier(bool filesystemSafe) const {
  if (!filesystemSafe) {
    return encodingIdentifier;
  }
  return SanitizeFilenameToken(encodingIdentifier);
}

bool EncodingBase::HasNoisyInitalization() const {
  return noisyInitalization;
}

bool EncodingBase::HasNoisyObservables() const {
  return noisyObservables;
}

double EncodingBase::ComputeSampleFidelity(
    const PauliEigenstate& initialization,
    const std::vector<QubitCoordinates>& qubitsToCheck,
    const QubitOutcomes& measurementRegister) const {
  double trialSample = 1.0;
  for (const QubitCoordinates& logicalQubit : qubitsToCheck) {
    const auto outcomeIt = measurementRegister.find(logicalQubit);
    if (outcomeIt == measurementRegister.end()) {
      throw std::runtime_error("EncodingBase::ComputeSampleFidelity: missing measurement outcome for logical qubit");
    }

    bool plusEigen = true;
    const auto initIt = initialization.find(logicalQubit);
    if (initIt != initialization.end()) {
      plusEigen = initIt->second.second;
    }

    const std::int8_t measurementOutcome = outcomeIt->second;
    const std::int8_t outcomeSign =
        ((measurementOutcome < 0) ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(1));
    if ((outcomeSign == -1 && plusEigen) || (outcomeSign == 1 && !plusEigen)) {
      return 0.0;
    }
  }

  return trialSample;
}

double EncodingBase::ComputeSampleObservableExpectation(
    const PauliOperator& observable,
    const QubitOutcomes& measurementRegister) const {
  int product = 1;
  for (const auto& [logicalQubit, letter] : observable.second) {
    (void)(letter);
    const auto outcomeIt = measurementRegister.find(logicalQubit);
    if (outcomeIt == measurementRegister.end()) {
      throw std::runtime_error(
          "EncodingBase::ComputeSampleObservableExpectation: missing measurement outcome for observable support qubit");
    }
    const std::int8_t measurementOutcome = outcomeIt->second;
    product *= ((measurementOutcome < 0) ? -1 : 1);
  }

  return product;
}

void EncodingBase::SaveReplayChecks(const std::filesystem::path&) const {
}

void EncodingBase::LoadReplayChecks(const std::filesystem::path&) {
}

bool EncodingBase::UsesReadoutParityFaultModel() const {
  return false;
}

void EncodingBase::CompleteCircuitTrace(CircuitExecutionTrace& trace) const {
  (void)trace;
}
