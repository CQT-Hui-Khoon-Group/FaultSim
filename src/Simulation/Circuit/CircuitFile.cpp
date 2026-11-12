////////////////////////////////////////////////////////////
/// @file CircuitFile.cpp
/// @brief Implementation of file-backed quantum circuit loading.
///
/// Loads supported instructions of the text format of Stim, a stabilizer-circuit simulator, and of OpenQASM (Open
/// Quantum Assembly Language) into the common circuit layout. Parsing helpers resolve qubit labels, initialization and
/// readout metadata, and reject unsupported instructions or conflicting targets within a cycle. Parsed
/// content identifies downstream artifacts; exact persisted identities validate
/// hash-based lookups before those artifacts can be reused.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "CircuitFile.hpp"

#include <Simulation/Configurator/Configurator.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cctype>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_set>
#include <utility>

////////////////////////////////////////////////////////////
/// @brief Largest number of randomly named staging directories tried when publishing a circuit identity.
////////////////////////////////////////////////////////////
static constexpr unsigned CIRCUIT_IDENTITY_STAGING_ATTEMPTS = 32;

CircuitFile::CircuitFile(
    const std::string& circuitIdentifier,
    const std::string& noiseScheme,
    const std::tuple<double, double, std::size_t>& noiseRange,
    const std::string& physicalMetric,
    const std::string& encodingScheme,
    const std::vector<std::string>& decoderNames,
    const std::string& simulatorIdentifier,
    const bool quickSimulation,
    const NoisePlacement noisePlacement,
    const double decompositionApproximationTolerance)
    : CircuitBase(
          circuitIdentifier,
          noiseScheme,
          noiseRange,
          physicalMetric,
          encodingScheme,
          decoderNames,
          quickSimulation,
          noisePlacement,
          decompositionApproximationTolerance) {
  auto [_, circuitArgs] = ParseParameterizedIdentifier(circuitIdentifier);
  const auto filePath = ResolveCircuitFilePath(circuitArgs);
  CircuitLayout loadedLayout = LoadCircuitFile(filePath);
  filesystemCircuitIdentifier = GetFilesystemIdentifier(circuitIdentifier, loadedLayout);
  const auto labels = InitializationAndObservableLabelsFromLogicalLayout(loadedLayout);
  CircuitConfigurationMap initalStateObservableConfigs;
  initalStateObservableConfigs[labels.first].emplace_back(labels.second, circuitIdentifier);

  auto [preparedLayout, anyNoisyInitializations, anyNoisyObservables] =
      PrepareCircuitFileLayoutForSetup(std::move(loadedLayout), noise);

  Setup(
      {{circuitIdentifier, std::move(preparedLayout)}},
      initalStateObservableConfigs,
      anyNoisyInitializations,
      anyNoisyObservables,
      simulatorIdentifier);
}

std::string CircuitFile::GetFilesystemIdentifier(const std::string& circuitIdentifier, const CircuitLayout& layout) {
  // JavaScript Object Notation (JSON) object keys have deterministic ordering, including unordered instruction maps.
  const auto bytes = nlohmann::json(layout).dump();
  const std::uint64_t fingerprint = HashFnv1a64(bytes);
  std::ostringstream suffix;
  suffix << std::hex << fingerprint;
  const auto identifier = SanitizeFilenameToken(circuitIdentifier) + "_Content_" + suffix.str();
  for (const auto& root : {DATA_PATH, RESULTS_PATH / "CollatedData", GetCircuitsPath() / "ContentIdentities"}) {
    ValidatePersistedIdentity(root / identifier, bytes);
  }
  return identifier;
}

void CircuitFile::ValidatePersistedIdentity(
    const std::filesystem::path& directory,
    const std::string& canonicalLayout) {
  const auto Matches = [&] {
    std::ifstream input(directory / "circuit-identity.json", std::ios::binary);
    std::string stored(canonicalLayout.size(), '\0');
    input.read(stored.data(), static_cast<std::streamsize>(stored.size()));
    return (input && stored == canonicalLayout && input.peek() == std::char_traits<char>::eof());
  };
  if (std::filesystem::exists(directory)) {
    if (Matches()) {
      return;
    }
    // A hash match alone never establishes reuse, so artifacts without a matching identity are discarded.
    std::filesystem::remove_all(directory);
  }
  std::filesystem::create_directories(directory.parent_path());
  std::random_device random;
  std::filesystem::path staging;
  for (unsigned attempt = 0; attempt < CIRCUIT_IDENTITY_STAGING_ATTEMPTS; ++attempt) {
    std::ostringstream name;
    name << ".circuit-identity-" << std::hex << random() << random() << random();
    const auto candidate = directory.parent_path() / name.str();
    if (std::filesystem::create_directory(candidate)) {
      staging = candidate;
      break;
    }
  }
  if (staging.empty()) {
    throw std::runtime_error("Could not reserve circuit identity staging directory.");
  }
  try {
    std::ofstream output(staging / "circuit-identity.json", std::ios::binary);
    output.write(canonicalLayout.data(), static_cast<std::streamsize>(canonicalLayout.size()));
    output.close();
    if (!output) {
      throw std::runtime_error("Could not write circuit identity: " + staging.string());
    }
    std::error_code error;
    std::filesystem::rename(staging, directory, error);
    if (error) {
      // Another caller may have published first. Never overwrite its identity.
      if (!std::filesystem::exists(directory)) {
        throw std::filesystem::filesystem_error("Publish circuit identity", staging, directory, error);
      }
      if (!Matches()) {
        throw std::runtime_error("Circuit content does not match persisted artifacts: " + directory.string());
      }
      std::filesystem::remove_all(staging);
    }
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove_all(staging, ignored);
    throw;
  }
}

std::pair<PauliEigenstate, std::size_t> CircuitFile::PauliEigenstateAndLeadingPrepCycleCount(
    const CircuitLayout& layout,
    const std::set<QubitCoordinates>& orderedLogicalQubits) {
  PauliEigenstate eigenstate;
  for (std::size_t index = 0; index < layout.size(); ++index) {
    std::string operation;
    if (!TryExtractSingleCycleUnaryOperation(layout[index], CIRCUIT_FILE_LOGICAL_PREP_PRIMITIVE_NAMES, operation)) {
      break;
    }
    const std::pair<char, bool> axisPlus = SINGLE_QUBIT_RESET_PRIMITIVE_TO_PAULI_EIGENSTATE.at(operation);
    for (const auto& qubit : layout[index].begin()->second) {
      if (!orderedLogicalQubits.contains(qubit)) {
        throw std::invalid_argument(
            "CircuitFile::PauliEigenstateAndLeadingPrepCycleCount: leading prep targets a coordinate outside the "
            "logical register.");
      }
      if (eigenstate.contains(qubit)) {
        if (eigenstate.at(qubit) != axisPlus) {
          throw std::invalid_argument(
              "CircuitFile::PauliEigenstateAndLeadingPrepCycleCount: conflicting Pauli preparation on a logical "
              "qubit.");
        }
      } else {
        eigenstate[qubit] = axisPlus;
      }
    }

    std::set<QubitCoordinates> assigned;
    for (const auto& [q, axisPair] : eigenstate) {
      (void)(axisPair);
      assigned.insert(q);
    }
    if (assigned == orderedLogicalQubits) {
      bool canonicalPlusZ = true;
      for (const auto& qubit : orderedLogicalQubits) {
        char axis = 'Z';
        bool plusEigen = true;
        const auto eigenIt = eigenstate.find(qubit);
        if (eigenIt != eigenstate.end()) {
          axis = eigenIt->second.first;
          plusEigen = eigenIt->second.second;
        }
        if (axis != 'Z' || !plusEigen) {
          canonicalPlusZ = false;
          break;
        }
      }
      if (canonicalPlusZ) {
        eigenstate.clear();
      }
      return {eigenstate, index + 1};
    }
  }
  if (!eigenstate.empty()) {
    std::set<QubitCoordinates> assigned;
    for (const auto& [q, axisPair] : eigenstate) {
      (void)(axisPair);
      assigned.insert(q);
    }
    if (assigned != orderedLogicalQubits) {
      throw std::invalid_argument(
          "CircuitFile::PauliEigenstateAndLeadingPrepCycleCount: leading Pauli resets do not cover every logical "
          "qubit before the first non-reset cycle.");
    }
  }
  return {PauliEigenstate{}, 0};
}

std::pair<bool, bool> CircuitFile::LogicalSpamNoiseFlagsFromLayout(const CircuitLayout& layout, Noise& noise) {
  bool anyNoisyInitializations = false;
  bool anyNoisyObservables = false;
  std::size_t cycleIndex = 0;
  for (const auto& instructionCycle : layout) {
    for (const auto& [operation, qubits] : instructionCycle) {
      if (CIRCUIT_FILE_LOGICAL_PREP_PRIMITIVE_NAMES.contains(operation)) {
        for (const auto& qubit : qubits) {
          if (noise.localization().IsNoisyOperation({cycleIndex, operation, {qubit}}, "Logical")) {
            anyNoisyInitializations = true;
          }
        }
      }
      if (CIRCUIT_FILE_LOGICAL_MEASUREMENT_PRIMITIVE_NAMES.contains(operation)) {
        for (const auto& qubit : qubits) {
          if (noise.localization().IsNoisyOperation({cycleIndex, operation, {qubit}}, "Logical")) {
            anyNoisyObservables = true;
          }
        }
      }
    }
    ++cycleIndex;
  }
  return {anyNoisyInitializations, anyNoisyObservables};
}

std::tuple<CircuitLayout, bool, bool> CircuitFile::PrepareCircuitFileLayoutForSetup(
    CircuitLayout loadedLayout,
    Noise& noise) {
  const auto labels = InitializationAndObservableLabelsFromLogicalLayout(loadedLayout);
  const auto rawSpam = LogicalSpamNoiseFlagsFromLayout(loadedLayout, noise);
  const std::set<QubitCoordinates> orderedLogicalQubitsForPrep = GetQubitCoordinates(loadedLayout);
  const std::size_t prepCycleCount =
      PauliEigenstateAndLeadingPrepCycleCount(loadedLayout, orderedLogicalQubitsForPrep).second;

  CircuitLayout working = std::move(loadedLayout);
  if (!rawSpam.first && prepCycleCount > 0) {
    if (prepCycleCount > working.size()) {
      throw std::invalid_argument("CircuitFile::PrepareCircuitFileLayoutForSetup: invalid leading prep depth.");
    }
    working.erase(working.begin(), working.begin() + static_cast<std::ptrdiff_t>(prepCycleCount));
  }

  if (working.empty()) {
    throw std::invalid_argument(
        "CircuitFile::PrepareCircuitFileLayoutForSetup: layout is empty after removing ideal initialization.");
  }

  bool implicitTerminalNoisy = false;
  if (labels.second.second.empty()) {
    const std::set<QubitCoordinates> afterStripQubits = GetQubitCoordinates(working);
    const std::uint64_t logicalTerminalCycleIndex = working.size() + 1;
    for (const auto& qubit : afterStripQubits) {
      char axis = 'Z';
      const auto prepIt = labels.first.find(qubit);
      if (prepIt != labels.first.end()) {
        axis = prepIt->second.first;
      }
      const std::string measurementOperation = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
      if (noise.localization().IsNoisyOperation(
              {logicalTerminalCycleIndex, measurementOperation, {qubit}}, "Logical")) {
        implicitTerminalNoisy = true;
        break;
      }
    }
  }

  if (implicitTerminalNoisy) {
    const std::set<QubitCoordinates> orderedSet = GetQubitCoordinates(working);
    const std::vector<QubitCoordinates> ordered(orderedSet.begin(), orderedSet.end());
    const std::size_t leadingResetCycles = CountLeadingRegisterWidePauliResets(working, ordered);
    if (leadingResetCycles > working.size()) {
      throw std::invalid_argument("CircuitFile::PrepareCircuitFileLayoutForSetup: invalid leading reset depth.");
    }
    CircuitLayout core;
    core.insert(core.end(), working.begin() + static_cast<std::ptrdiff_t>(leadingResetCycles), working.end());
    if (core.empty()) {
      throw std::invalid_argument(
          "CircuitFile::PrepareCircuitFileLayoutForSetup: empty logical core before implicit noisy terminal "
          "augmentation.");
    }
    const CircuitLayout inverseCore = ConstructInverseCircuit(core);
    working.insert(working.end(), inverseCore.begin(), inverseCore.end());
    InstructionCycle terminalCycle;
    for (const auto& qubit : ordered) {
      char axis = 'Z';
      const auto prepIt = labels.first.find(qubit);
      if (prepIt != labels.first.end()) {
        axis = prepIt->second.first;
      }
      const std::string measOp = SINGLE_QUBIT_BASIS_TO_MEASUREMENT_PRIMITIVE.at(axis);
      terminalCycle[measOp].push_back(qubit);
    }
    working.push_back(terminalCycle);
  }

  const auto finalSpam = LogicalSpamNoiseFlagsFromLayout(working, noise);
  return {std::move(working), finalSpam.first, finalSpam.second};
}

std::string CircuitFile::NormalizeArgumentFormat(const std::string& circuitArgs) {
  return ResolveCircuitFilePath(circuitArgs).lexically_normal().generic_string();
}

std::vector<std::string> CircuitFile::GetComponentCircuitConfigurations(const std::string& circuitArgs) {
  return {ConstructParameterizedIdentifier("CircuitFile", NormalizeArgumentFormat(circuitArgs))};
}

std::pair<std::size_t, std::size_t> CircuitFile::GetLogicalQubitAndGateCount(const std::string& circuitArgs) {
  const CircuitLayout circuitLayout = LoadCircuitFile(ResolveCircuitFilePath(circuitArgs));
  const std::set<QubitCoordinates> logicalQubits = GetQubitCoordinates(circuitLayout);
  if (logicalQubits.empty()) {
    throw std::invalid_argument("CircuitFile::GetLogicalQubitAndGateCount: circuit has no logical qubits");
  }

  const std::size_t initializationCycleCount =
      PauliEigenstateAndLeadingPrepCycleCount(circuitLayout, logicalQubits).second;
  std::size_t measurementCycleCount = 0;
  for (std::size_t cycleIndex = circuitLayout.size(); cycleIndex > initializationCycleCount; --cycleIndex) {
    std::string operation;
    if (!TryExtractSingleCycleUnaryOperation(
            circuitLayout[cycleIndex - 1], CIRCUIT_FILE_LOGICAL_MEASUREMENT_PRIMITIVE_NAMES, operation)) {
      break;
    }
    ++measurementCycleCount;
  }

  const auto bodyBegin = circuitLayout.begin() + initializationCycleCount;
  const auto bodyEnd = circuitLayout.end() - measurementCycleCount;
  const CircuitLayout bodyCircuitLayout(bodyBegin, bodyEnd);
  return {logicalQubits.size(), CountCircuitGates(bodyCircuitLayout)};
}

bool CircuitFile::HasSPAMErrors(const std::string& circuitArgs, Noise& noise) {
  CircuitLayout loadedLayout = LoadCircuitFile(ResolveCircuitFilePath(circuitArgs));
  const auto [preparedLayout, noisyInit, noisyObs] = PrepareCircuitFileLayoutForSetup(std::move(loadedLayout), noise);
  (void)(preparedLayout);
  return noisyInit || noisyObs;
}

bool CircuitFile::ComponentsShareCircuitBody(const std::string& circuitArgs, Noise& noise) {
  (void)(circuitArgs);
  (void)(noise);
  return false;
}

std::vector<std::vector<double>> CircuitFile::AggregateData(
    const std::string&,
    const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
    std::tuple<int, int, int> uncertaintyColumns,
    double confidenceLevel) {
  (void)(uncertaintyColumns);
  (void)(confidenceLevel);
  if (componentResults.size() != 1) {
    throw std::invalid_argument("CircuitFile::AggregateData expects exactly one component result.");
  }
  return componentResults.begin()->second;
}

std::unique_ptr<CircuitBase> CircuitFile::Clone() const {
  return std::make_unique<CircuitFile>(*this);
}

std::filesystem::path CircuitFile::ResolveCircuitFilePath(const std::string& circuitArgs) {
  const std::filesystem::path rawPath = StripMatchingQuotes(Trim(circuitArgs));
  if (rawPath.empty()) {
    throw std::invalid_argument("CircuitFile: empty circuit file path.");
  }

  const std::filesystem::path projectRoot = GetProjectRootPath();
  const std::vector<std::filesystem::path> candidatePaths = {
      rawPath,
      GetCircuitsPath() / rawPath,
      GetCircuitFileDir() / rawPath,
      projectRoot / rawPath,
      projectRoot / GetCircuitsPath() / rawPath,
      projectRoot / GetCircuitFileDir() / rawPath,
  };

  for (const auto& candidate : candidatePaths) {
    if (std::filesystem::exists(candidate)) {
      return candidate;
    }
  }

  return rawPath;
}

CircuitLayout CircuitFile::LoadCircuitFile(const std::filesystem::path& filePath) {
  if (!std::filesystem::exists(filePath)) {
    throw std::invalid_argument("CircuitFile: file does not exist: " + filePath.string());
  }

  const std::string extension = ToUpperCopy(filePath.extension().string());
  CircuitLayout layout;
  if (extension == ".STIM") {
    layout = ParseStimCircuit(filePath);
  } else if (extension == ".QASM") {
    layout = ParseQasmCircuit(filePath);
  } else {
    throw std::invalid_argument("CircuitFile: unsupported file extension '" + filePath.extension().string() + "'");
  }
  for (std::size_t cycle = 0; cycle < layout.size(); ++cycle) {
    ValidateDisjointTargets(layout[cycle], cycle);
  }
  return layout;
}

std::filesystem::path GetProjectRootPath() {
  return std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
}

std::string Trim(const std::string& input) {
  const auto start = input.find_first_not_of(" \t\n\r\f\v");
  if (start == std::string::npos) {
    return "";
  }
  const auto end = input.find_last_not_of(" \t\n\r\f\v");
  return input.substr(start, end - start + 1);
}

std::string ToUpperCopy(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char token) {
    return static_cast<char>(std::toupper(token));
  });
  return value;
}

std::string StripMatchingQuotes(const std::string& value) {
  if (value.size() >= 2 &&
      ((value.front() == '"' && value.back() == '"') || (value.front() == '\'' && value.back() == '\''))) {
    return value.substr(1, value.size() - 2);
  }
  return value;
}

std::vector<std::string> SplitCommaSeparated(const std::string& value) {
  std::vector<std::string> parts;
  std::stringstream ss(value);
  std::string part;
  while (std::getline(ss, part, ',')) {
    parts.push_back(Trim(part));
  }
  return parts;
}

std::vector<QubitCoordinates> ParseStimTargets(
    const std::vector<std::string>& tokens,
    const std::string& rawInstruction) {
  ////////////////////////////////////////////////////////////
  /// @brief Recognizes a plain decimal Stim qubit target.
  ////////////////////////////////////////////////////////////
  static const std::regex qubitTargetRegex(R"([0-9]+)");
  std::vector<QubitCoordinates> targets;
  targets.reserve(tokens.size());
  for (const auto& token : tokens) {
    if (token.starts_with("rec[") || token.starts_with("sweep[") || token.starts_with("!rec[") ||
        token.starts_with("!sweep[")) {
      throw std::invalid_argument(
          "FaultSim is not compatible with classically controlled operations. Found Stim target '" + token +
          "' in instruction: " + rawInstruction);
    }
    if (!std::regex_match(token, qubitTargetRegex)) {
      throw std::invalid_argument(
          "CircuitFile: unsupported Stim target '" + token + "' in instruction: " + rawInstruction);
    }
    const std::uint64_t parsed = ParseUInt64(token, "CircuitFile Stim target");
    targets.push_back(EncodeFlatQubitIndex(parsed));
  }
  return targets;
}

bool IsKnownNonCliffordStimGate(const std::string& gateName) {
  ////////////////////////////////////////////////////////////
  /// @brief Non-Clifford gate names rejected with the non-Clifford message.
  ////////////////////////////////////////////////////////////
  static const std::unordered_set<std::string> nonCliffordStimGates = {"T", "T_DAG", "CCX", "CCZ", "TOFFOLI"};
  return nonCliffordStimGates.contains(gateName);
}

std::string MapStimGate(const std::string& gateName, std::size_t numTargets) {
  ////////////////////////////////////////////////////////////
  /// @brief Supported Stim gate spellings mapped to FaultSim operation labels.
  ////////////////////////////////////////////////////////////
  static const std::unordered_map<std::string, std::string> gateMap = {
      {"I", "I"},
      {"H", "H"},
      {"S", "S"},
      {"S_DAG", "St"},
      {"X", "X"},
      {"Y", "Y"},
      {"Z", "Z"},
      {"R", "RZ"},
      {"RZ", "RZ"},
      {"RX", "RX"},
      {"RY", "RY"},
      {"M", "MZ"},
      {"MZ", "MZ"},
      {"MX", "MX"},
      {"MY", "MY"},
      {"SQRT_X", "SqrtX"},
      {"CX", "CNOT"},
      {"CNOT", "CNOT"},
      {"CZ", "CZ"},
      {"CY", "CY"},
      {"XCY", "XCY"},
      {"SWAP", "SWAP"},
      {"SQRT_X_DAG", "SqrtXt"},
  };

  const auto gateIt = gateMap.find(gateName);
  if (gateIt == gateMap.end()) {
    if (IsKnownNonCliffordStimGate(gateName)) {
      throw std::invalid_argument(
          "FaultSim is not compatible with non-Clifford operations. Found Stim gate '" + gateName + "'");
    }
    throw std::invalid_argument("CircuitFile: unsupported Stim gate '" + gateName + "'");
  }

  const bool isTwoQubitGate =
      (gateIt->second == "CNOT" || gateIt->second == "CZ" || gateIt->second == "CY" || gateIt->second == "XCY" ||
       gateIt->second == "SWAP");
  if (numTargets == 0) {
    throw std::invalid_argument("CircuitFile: Stim gate '" + gateName + "' requires at least one target");
  }
  if (isTwoQubitGate && (numTargets % 2 != 0)) {
    throw std::invalid_argument("CircuitFile: Stim gate '" + gateName + "' requires an even number of targets");
  }
  return gateIt->second;
}

CircuitLayout ParseStimCircuit(const std::filesystem::path& filePath) {
  std::ifstream file(filePath);
  if (!file.is_open()) {
    throw std::runtime_error("CircuitFile: failed to open Stim file '" + filePath.string() + "'");
  }

  CircuitLayout circuitLayout;
  InstructionCycle currentCycle;

  auto FlushCycle = [&]() {
    if (!currentCycle.empty()) {
      circuitLayout.push_back(currentCycle);
      currentCycle.clear();
    }
  };

  std::string line;
  while (std::getline(file, line)) {
    const auto commentPos = line.find('#');
    if (commentPos != std::string::npos) {
      line = line.substr(0, commentPos);
    }
    line = Trim(line);
    if (line.empty()) {
      continue;
    }
    if (line == "TICK") {
      FlushCycle();
      continue;
    }

    std::stringstream ss(line);
    std::string gateName;
    ss >> gateName;
    gateName = ToUpperCopy(gateName);

    std::vector<std::string> targetTokens;
    std::string targetToken;
    while (ss >> targetToken) {
      targetTokens.push_back(targetToken);
    }

    const std::string operation = MapStimGate(gateName, targetTokens.size());
    const std::vector<QubitCoordinates> targets = ParseStimTargets(targetTokens, line);
    auto& qubits = currentCycle[operation];
    for (const QubitCoordinates& target : targets) {
      qubits.push_back(target);
    }
  }

  FlushCycle();

  if (circuitLayout.empty()) {
    throw std::invalid_argument(
        "CircuitFile: Stim file '" + filePath.string() + "' did not contain any supported circuit operations");
  }

  return circuitLayout;
}

bool IsKnownNonCliffordQasmGate(const std::string& gateName) {
  ////////////////////////////////////////////////////////////
  /// @brief QASM gate names rejected without parameter-dependent Clifford simplification.
  ////////////////////////////////////////////////////////////
  static const std::unordered_set<std::string> nonCliffordQasmGates = {
      "T",  "TDG", "U",   "U1",  "U2", "U3",  "P",   "PHASE", "RX",  "RY",  "RZ",       "CCX",       "CCZ", "CSWAP",
      "CP", "CRX", "CRY", "CRZ", "CU", "CU1", "CU3", "RXX",   "RYY", "RZZ", "XXPLUSYY", "XXMINUSYY", "ECR"};
  return nonCliffordQasmGates.contains(gateName);
}

std::vector<QubitCoordinates> ResolveQasmOperand(
    const std::string& operand,
    const RegisterSizes& qubitRegisters,
    const RegisterOffsets& qubitRegisterOffsets) {
  ////////////////////////////////////////////////////////////
  /// @brief Captures a QASM register name and one decimal element index.
  ////////////////////////////////////////////////////////////
  static const std::regex indexedRegisterRegex(R"(^([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]$)");

  ////////////////////////////////////////////////////////////
  /// @brief Recognizes a whole-register QASM operand.
  ////////////////////////////////////////////////////////////
  static const std::regex plainRegisterRegex(R"(^[A-Za-z_][A-Za-z0-9_]*$)");
  std::smatch match;
  const std::string trimmedOperand = Trim(operand);

  if (std::regex_match(trimmedOperand, match, indexedRegisterRegex)) {
    const std::string registerName = match[1].str();
    const std::size_t index = ParseSize(match[2].str(), "CircuitFile QASM qubit index");
    if (!qubitRegisters.contains(registerName)) {
      throw std::invalid_argument("CircuitFile: unknown QASM qubit register '" + registerName + "'");
    }
    if (index >= qubitRegisters.at(registerName)) {
      throw std::invalid_argument("CircuitFile: QASM qubit index out of range for register '" + registerName + "'");
    }
    const std::size_t flat = qubitRegisterOffsets.at(registerName) + index;
    return {EncodeFlatQubitIndex(flat)};
  }

  if (std::regex_match(trimmedOperand, plainRegisterRegex)) {
    if (!qubitRegisters.contains(trimmedOperand)) {
      throw std::invalid_argument("CircuitFile: unknown QASM qubit register '" + trimmedOperand + "'");
    }
    std::vector<QubitCoordinates> qubits;
    qubits.reserve(qubitRegisters.at(trimmedOperand));
    for (std::size_t index = 0; index < qubitRegisters.at(trimmedOperand); ++index) {
      const std::size_t flat = qubitRegisterOffsets.at(trimmedOperand) + index;
      qubits.push_back(EncodeFlatQubitIndex(flat));
    }
    return qubits;
  }

  throw std::invalid_argument("CircuitFile: unsupported QASM operand '" + trimmedOperand + "'");
}

std::vector<QubitCoordinates> ResolveQasmOperationTargets(
    const std::vector<std::string>& rawOperands,
    const RegisterSizes& qubitRegisters,
    const RegisterOffsets& qubitRegisterOffsets,
    std::size_t gateArity,
    const std::string& statement) {
  std::vector<std::vector<QubitCoordinates>> operandGroups;
  operandGroups.reserve(rawOperands.size());
  for (const auto& operand : rawOperands) {
    operandGroups.push_back(ResolveQasmOperand(operand, qubitRegisters, qubitRegisterOffsets));
  }

  std::vector<QubitCoordinates> targets;
  if (gateArity == 1) {
    for (const auto& operandGroup : operandGroups) {
      targets.insert(targets.end(), operandGroup.begin(), operandGroup.end());
    }
    return targets;
  }

  if (gateArity == 2 && operandGroups.size() == 2 && operandGroups[0].size() == operandGroups[1].size()) {
    for (std::size_t pairIndex = 0; pairIndex < operandGroups[0].size(); ++pairIndex) {
      targets.push_back(operandGroups[0][pairIndex]);
      targets.push_back(operandGroups[1][pairIndex]);
    }
    return targets;
  }

  const bool allSingletons =
      std::all_of(operandGroups.begin(), operandGroups.end(), [](const auto& group) { return group.size() == 1; });
  if (gateArity == 2 && allSingletons && (operandGroups.size() % 2 == 0)) {
    for (const auto& group : operandGroups) {
      targets.push_back(group.front());
    }
    return targets;
  }

  throw std::invalid_argument("CircuitFile: unsupported QASM operand grouping in statement: " + statement);
}

CircuitLayout ParseQasmCircuit(const std::filesystem::path& filePath) {
  std::ifstream file(filePath);
  if (!file.is_open()) {
    throw std::runtime_error("CircuitFile: failed to open QASM file '" + filePath.string() + "'");
  }

  RegisterSizes qubitRegisters;
  RegisterOffsets qubitRegisterOffsets;
  std::vector<std::string> statements;
  std::size_t nextQubitOffset = 0;

  std::string line;
  std::string statementBuffer;
  while (std::getline(file, line)) {
    const auto commentPos = line.find("//");
    if (commentPos != std::string::npos) {
      line = line.substr(0, commentPos);
    }

    statementBuffer += " " + line;
    std::size_t semicolonPos = statementBuffer.find(';');
    while (semicolonPos != std::string::npos) {
      const std::string statement = Trim(statementBuffer.substr(0, semicolonPos));
      if (!statement.empty()) {
        statements.push_back(statement);
      }
      statementBuffer = statementBuffer.substr(semicolonPos + 1);
      semicolonPos = statementBuffer.find(';');
    }
  }

  if (!Trim(statementBuffer).empty()) {
    throw std::invalid_argument("CircuitFile: unterminated QASM statement in '" + filePath.string() + "'");
  }

  ////////////////////////////////////////////////////////////
  /// @brief Recognizes an OPENQASM version declaration.
  ////////////////////////////////////////////////////////////
  static const std::regex openQasmRegex(R"(^OPENQASM\s+[0-9]+(\.[0-9]+)?$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Recognizes a quoted QASM include directive.
  ////////////////////////////////////////////////////////////
  static const std::regex includeRegex(R"(^include\s+\"[^\"]+\"$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Captures the kind, name, and size of a QASM 2 register declaration.
  ////////////////////////////////////////////////////////////
  static const std::regex qasm2RegisterRegex(R"(^(qreg|creg)\s+([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Captures the kind, size, and name of a QASM 3 register declaration.
  ////////////////////////////////////////////////////////////
  static const std::regex qasm3RegisterRegex(R"(^(qubit|bit)\[(\d+)\]\s+([A-Za-z_][A-Za-z0-9_]*)$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Captures quantum source and classical destination in arrow-form measurement.
  ////////////////////////////////////////////////////////////
  static const std::regex measureArrowRegex(R"(^measure\s+(.+)\s*->\s*(.+)$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Captures classical destination and quantum source in assignment-form measurement.
  ////////////////////////////////////////////////////////////
  static const std::regex measureAssignRegex(R"(^(.+)\s*=\s*measure\s+(.+)$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Captures the quantum operand of a reset instruction.
  ////////////////////////////////////////////////////////////
  static const std::regex resetRegex(R"(^reset\s+(.+)$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Recognizes barrier statements, which are skipped.
  ////////////////////////////////////////////////////////////
  static const std::regex barrierRegex(R"(^barrier\b.*$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Recognizes unsupported classical control-flow statements.
  ////////////////////////////////////////////////////////////
  static const std::regex classicalControlRegex(R"(^(if|while|for|switch)\b.*$)", std::regex::icase);

  ////////////////////////////////////////////////////////////
  /// @brief Captures a parameterized gate's name, parameter text, and operands for validation.
  ////////////////////////////////////////////////////////////
  static const std::regex parameterizedGateRegex(R"(^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s+(.+)$)");

  ////////////////////////////////////////////////////////////
  /// @brief Captures an unparameterized gate name and its operands.
  ////////////////////////////////////////////////////////////
  static const std::regex gateRegex(R"(^([A-Za-z_][A-Za-z0-9_]*)\s+(.+)$)");
  std::smatch match;

  CircuitLayout circuitLayout;
  for (const auto& statement : statements) {
    if (std::regex_match(statement, openQasmRegex) || std::regex_match(statement, includeRegex) ||
        std::regex_match(statement, barrierRegex)) {
      continue;
    }

    if (std::regex_match(statement, classicalControlRegex)) {
      throw std::invalid_argument(
          "FaultSim is not compatible with classically controlled operations. Found QASM statement: " + statement);
    }

    if (std::regex_match(statement, match, qasm2RegisterRegex)) {
      const std::string registerType = ToUpperCopy(match[1].str());
      const std::string registerName = match[2].str();
      const std::size_t registerSize = ParseSize(match[3].str(), "CircuitFile QASM register size");
      if (registerType == "QREG") {
        qubitRegisters[registerName] = registerSize;
        qubitRegisterOffsets[registerName] = nextQubitOffset;
        nextQubitOffset += registerSize;
      }
      continue;
    }

    if (std::regex_match(statement, match, qasm3RegisterRegex)) {
      const std::string registerType = ToUpperCopy(match[1].str());
      const std::size_t registerSize = ParseSize(match[2].str(), "CircuitFile QASM register size");
      const std::string registerName = match[3].str();
      if (registerType == "QUBIT") {
        qubitRegisters[registerName] = registerSize;
        qubitRegisterOffsets[registerName] = nextQubitOffset;
        nextQubitOffset += registerSize;
      }
      continue;
    }

    if (std::regex_match(statement, match, measureArrowRegex) ||
        std::regex_match(statement, match, measureAssignRegex)) {
      const std::string operandExpression =
          ((ToUpperCopy(statement).find("MEASURE") == 0) ? match[1].str() : match[2].str());
      const auto targets = ResolveQasmOperationTargets(
          SplitCommaSeparated(operandExpression), qubitRegisters, qubitRegisterOffsets, 1, statement);
      circuitLayout.push_back({{"MZ", targets}});
      continue;
    }

    if (std::regex_match(statement, match, resetRegex)) {
      const auto targets = ResolveQasmOperationTargets(
          SplitCommaSeparated(match[1].str()), qubitRegisters, qubitRegisterOffsets, 1, statement);
      circuitLayout.push_back({{"RZ", targets}});
      continue;
    }

    if (std::regex_match(statement, match, parameterizedGateRegex)) {
      const std::string gateName = ToUpperCopy(match[1].str());
      throw std::invalid_argument(
          "FaultSim is not compatible with non-Clifford operations. Found parameterized QASM gate '" + gateName +
          "' in statement: " + statement);
    }

    if (!std::regex_match(statement, match, gateRegex)) {
      throw std::invalid_argument("CircuitFile: unsupported QASM statement: " + statement);
    }

    const std::string gateName = ToUpperCopy(match[1].str());
    const std::vector<std::string> rawOperands = SplitCommaSeparated(match[2].str());

    ////////////////////////////////////////////////////////////
    /// @brief Supported QASM gate spellings mapped to FaultSim labels and required arities.
    ////////////////////////////////////////////////////////////
    static const std::unordered_map<std::string, std::pair<std::string, std::size_t>> qasmGateMap = {
        {"ID", {"I", 1}},
        {"I", {"I", 1}},
        {"H", {"H", 1}},
        {"S", {"S", 1}},
        {"SDG", {"St", 1}},
        {"SX", {"SqrtX", 1}},
        {"SXDG", {"SqrtXt", 1}},
        {"X", {"X", 1}},
        {"Y", {"Y", 1}},
        {"Z", {"Z", 1}},
        {"CX", {"CNOT", 2}},
        {"CNOT", {"CNOT", 2}},
        {"CZ", {"CZ", 2}},
        {"SWAP", {"SWAP", 2}},
    };
    const auto gateIt = qasmGateMap.find(gateName);
    if (gateIt == qasmGateMap.end()) {
      if (IsKnownNonCliffordQasmGate(gateName)) {
        throw std::invalid_argument(
            "FaultSim is not compatible with non-Clifford operations. Found QASM gate '" + match[1].str() + "'");
      }
      throw std::invalid_argument("CircuitFile: unsupported QASM gate '" + match[1].str() + "'");
    }

    const auto targets = ResolveQasmOperationTargets(
        rawOperands, qubitRegisters, qubitRegisterOffsets, gateIt->second.second, statement);
    circuitLayout.push_back({{gateIt->second.first, targets}});
  }

  if (circuitLayout.empty()) {
    throw std::invalid_argument(
        "CircuitFile: QASM file '" + filePath.string() + "' did not contain any supported circuit operations");
  }

  return circuitLayout;
}

bool CircuitFile::TryExtractSingleCycleUnaryOperation(
    const InstructionCycle& cycle,
    const std::unordered_set<std::string>& allowedOperations,
    std::string& outOperationName) {
  if (cycle.size() != 1) {
    return false;
  }
  const auto& [operation, qubits] = *cycle.begin();
  if (!allowedOperations.contains(operation)) {
    return false;
  }
  (void)(qubits);
  outOperationName = operation;
  return true;
}

std::pair<PauliEigenstate, PauliOperator> CircuitFile::InitializationAndObservableLabelsFromLogicalLayout(
    const CircuitLayout& layout) {
  if (layout.empty()) {
    throw std::invalid_argument(
        "CircuitFile::InitializationAndObservableLabelsFromLogicalLayout: layout must not be empty.");
  }
  const std::set<QubitCoordinates> orderedLogicalQubits = GetQubitCoordinates(layout);
  const PauliEigenstate initialization = PauliEigenstateAndLeadingPrepCycleCount(layout, orderedLogicalQubits).first;

  PauliOperator observable{false, {}};
  for (std::size_t index = layout.size(); index-- > 0;) {
    std::string operation;
    if (!TryExtractSingleCycleUnaryOperation(
            layout[index], CIRCUIT_FILE_LOGICAL_MEASUREMENT_PRIMITIVE_NAMES, operation)) {
      break;
    }
    const char letter = SINGLE_QUBIT_MEASUREMENT_PRIMITIVE_TO_BASIS.at(operation);
    for (const auto& qubit : layout[index].begin()->second) {
      if (!orderedLogicalQubits.contains(qubit)) {
        throw std::invalid_argument(
            "CircuitFile::InitializationAndObservableLabelsFromLogicalLayout: terminal measurement targets a "
            "coordinate outside the logical register.");
      }
      if (observable.second.contains(qubit)) {
        if (observable.second.at(qubit) != letter) {
          throw std::invalid_argument(
              "CircuitFile::InitializationAndObservableLabelsFromLogicalLayout: conflicting terminal Pauli on a "
              "logical qubit.");
        }
      } else {
        observable.second[qubit] = letter;
      }
    }
  }

  return {initialization, observable};
}

std::filesystem::path GetCircuitFileDir() {
  return GetCircuitsPath() / "CircuitFiles";
}
