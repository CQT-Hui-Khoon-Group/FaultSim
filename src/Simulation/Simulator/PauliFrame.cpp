////////////////////////////////////////////////////////////
/// @file PauliFrame.cpp
/// @brief Lightweight Pauli-frame representation and Clifford evolution utilities.
///
/// Implements the PauliFrame class which stores per-qubit Pauli corrections and
/// updates them under Clifford conjugation. It mirrors the coordinate mapping and
/// operation naming of StabilizerState for drop-in circuit evolution where only
/// Pauli tracking is desired.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "PauliFrame.hpp"
#include "OperationBatch.hpp"

#include <Simulation/Noise/Channel/ChannelCalculations.hpp>

#include <sstream>
#include <stdexcept>

PauliFrame::PauliFrame(uint64_t numQubits)
    : numQubits(numQubits),
      packed64Cols((numQubits + 63) >> 6),
      xBits(packed64Cols, 0ULL),
      zBits(packed64Cols, 0ULL) {}

uint64_t PauliFrame::GetNumQubits() const {
  return numQubits;
}

std::uint64_t PauliFrame::GetQubitID(
    const QubitCoordinates& qubit) {
  if (!qubitCoordinateToID.contains(qubit)) {
    const std::uint64_t id = qubitCoordinateToID.size();
    qubitCoordinateToID[qubit] = id;
    qubitIDToCoordinate[id] = qubit;
    if (id >= numQubits) {
      AddQubits((numQubits * 0.1) + 1);
    }
    return id;
  }
  return qubitCoordinateToID.at(qubit);
}

std::vector<std::uint64_t> PauliFrame::GetQubitIDs(
    const std::vector<QubitCoordinates>& qubits) {
  std::vector<std::uint64_t> qubitIDs;
  qubitIDs.reserve(qubits.size());
  for (const auto& qubit : qubits) {
    qubitIDs.push_back(GetQubitID(qubit));
  }
  return qubitIDs;
}

void PauliFrame::ApplyInstructionCycle(const InstructionCycle& instructionCycle) {
  for (const auto& [operation, qubits] : instructionCycle) {
    ApplyOperation(operation, qubits);
  }
}

void PauliFrame::ApplyTemplatedOperation(
    const CircuitLayout& templateCircuit,
    const std::uint16_t numQubits,
    const std::vector<QubitCoordinates>& qubits) {
  if (numQubits == 0) {
    throw std::invalid_argument("PauliFrame::ApplyTemplatedOperation: numQubits must be positive.");
  }
  if (qubits.size() % numQubits != 0) {
    throw std::invalid_argument(
        "PauliFrame::ApplyTemplatedOperation: qubit count " + std::to_string(qubits.size()) +
        " is not divisible by numQubits " + std::to_string(numQubits));
  }

  for (std::size_t groupStart = 0; groupStart < qubits.size(); groupStart += numQubits) {
    for (const auto& templateInstructionCycle : templateCircuit) {
      for (const auto& [innerOperation, templateTargets] : templateInstructionCycle) {
        std::vector<QubitCoordinates> mappedQubits;
        mappedQubits.reserve(templateTargets.size());
        for (const auto& templateQubit : templateTargets) {
          mappedQubits.push_back(qubits[groupStart + templateQubit.at(0)]);
        }
        ApplyOperation(innerOperation, mappedQubits);
      }
    }
  }
}

void PauliFrame::ApplyOperation(
    const std::string& operation, 
    const std::vector<QubitCoordinates>& qubits) {
  if (qubits.empty()) {
    return;
  }
  auto qubitIDs = GetQubitIDs(qubits);

  if (operation == "I") {
    I(qubitIDs);
  } else if (operation == "X") {
    X(qubitIDs);
  } else if (operation == "Y") {
    Y(qubitIDs);
  } else if (operation == "Z") {
    Z(qubitIDs);
  } else if (operation == "H") {
    H(qubitIDs);
  } else if (operation == "S") {
    S(qubitIDs);
  } else if (operation == "St") {
    St(qubitIDs);
  } else if (operation == "SqrtX") {
    SqrtX(qubitIDs);
  } else if (operation == "SqrtXt") {
    SqrtXt(qubitIDs);
  } else if (operation == "V") {
    V(qubitIDs);
  } else if (operation == "W") {
    W(qubitIDs);
  } else if (operation == "HX") {
    HX(qubitIDs);
  } else if (operation == "HY") {
    HY(qubitIDs);
  } else if (operation == "HZ") {
    HZ(qubitIDs);
  } else if (operation == "VX") {
    VX(qubitIDs);
  } else if (operation == "VY") {
    VY(qubitIDs);
  } else if (operation == "VZ") {
    VZ(qubitIDs);
  } else if (operation == "WX") {
    WX(qubitIDs);
  } else if (operation == "WY") {
    WY(qubitIDs);
  } else if (operation == "WZ") {
    WZ(qubitIDs);
  } else if (operation == "HW") {
    HW(qubitIDs);
  } else if (operation == "HWX") {
    HWX(qubitIDs);
  } else if (operation == "HWY") {
    HWY(qubitIDs);
  } else if (operation == "HWZ") {
    HWZ(qubitIDs);
  } else if (operation == "HV") {
    HV(qubitIDs);
  } else if (operation == "HVX") {
    HVX(qubitIDs);
  } else if (operation == "HVY") {
    HVY(qubitIDs);
  } else if (operation == "HVZ") {
    HVZ(qubitIDs);
  } else if (operation == "CNOT" || operation == "CX") {
    CNOT(qubitIDs);
  } else if (operation == "CZ") {
    CZ(qubitIDs);
  } else if (operation == "CY") {
    CY(qubitIDs);
  } else if (operation == "XCY") {
    XCY(qubitIDs);
  } else if (operation == "SWAP") {
    SWAP(qubitIDs);
  } else if (operation.size() == 5 && operation[0] == 'R' && operation[1] == 'G' &&
             operation[2] == 'H' && operation[3] == 'Z') {
    const std::uint16_t n = static_cast<std::uint16_t>(operation.back() - '0');
    ApplyTemplatedOperation(GetGhzCircuitLayout(n), n, qubits);
  } else {
    const auto& twoQubitStabilizerCircuits = GetStabilizerChannelCircuitLayouts(2);
    if (twoQubitStabilizerCircuits.contains(operation)) {
      ApplyTemplatedOperation(twoQubitStabilizerCircuits.at(operation), 2, qubits);
    } else {
      throw std::invalid_argument("PauliFrame::ApplyOperation: invalid gate name: " + operation);
    }
  }
}

void PauliFrame::AddQubits(const std::uint64_t additionalQubits) {
  if (additionalQubits == 0) {
    return;
  }
  uint64_t oldPacked = packed64Cols;
  numQubits += additionalQubits;
  packed64Cols = (numQubits + 63) >> 6;
  if (packed64Cols > oldPacked) {
    xBits.resize(packed64Cols, 0ULL);
    zBits.resize(packed64Cols, 0ULL);
  }
}

void PauliFrame::ToggleX(const std::vector<QubitCoordinates>& qubits) {
  auto qubitIDs = GetQubitIDs(qubits);
  for (const auto& qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    SetXBit(qubitID, !xVal);
  }
}

void PauliFrame::ToggleZ(const std::vector<QubitCoordinates>& qubits) {
  auto qubitIDs = GetQubitIDs(qubits);
  for (const auto& qubitID : qubitIDs) {
    bool zVal = GetZBit(qubitID);
    SetZBit(qubitID, !zVal);
  }
}

void PauliFrame::ToggleY(const std::vector<QubitCoordinates>& qubits) {
  auto qubitIDs = GetQubitIDs(qubits);
  for (const auto& qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetXBit(qubitID, !zVal);
    SetZBit(qubitID, !xVal);
  }
}

void PauliFrame::I(const std::vector<std::uint64_t>& qubitIDs) {
  (void)qubitIDs;
}

void PauliFrame::X(const std::vector<std::uint64_t>& qubitIDs) {
  (void)qubitIDs;
}

void PauliFrame::Y(const std::vector<std::uint64_t>& qubitIDs) {
  (void)qubitIDs;
}

void PauliFrame::Z(const std::vector<std::uint64_t>& qubitIDs) {
  (void)qubitIDs;
}

void PauliFrame::H(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetXBit(qubitID, zVal);
    SetZBit(qubitID, xVal);
  }
}

void PauliFrame::S(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetZBit(qubitID, zVal ^ xVal);
  }
}

void PauliFrame::St(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetZBit(qubitID, zVal ^ xVal);
  }
}

void PauliFrame::SqrtX(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetXBit(qubitID, xVal ^ zVal);
  }
}

void PauliFrame::SqrtXt(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetXBit(qubitID, xVal ^ zVal);
  }
}

void PauliFrame::V(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetXBit(qubitID, zVal);
    SetZBit(qubitID, zVal ^ xVal);
  }
}

void PauliFrame::W(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetXBit(qubitID, zVal ^ xVal);
    SetZBit(qubitID, xVal);
  }
}

void PauliFrame::HX(const std::vector<std::uint64_t>& qubitIDs) {
  H(qubitIDs);
}

void PauliFrame::HY(const std::vector<std::uint64_t>& qubitIDs) {
  H(qubitIDs);
}

void PauliFrame::HZ(const std::vector<std::uint64_t>& qubitIDs) {
  H(qubitIDs);
}

void PauliFrame::VX(const std::vector<std::uint64_t>& qubitIDs) {
  V(qubitIDs);
}

void PauliFrame::VY(const std::vector<std::uint64_t>& qubitIDs) {
  V(qubitIDs);
}

void PauliFrame::VZ(const std::vector<std::uint64_t>& qubitIDs) {
  V(qubitIDs);
}

void PauliFrame::WX(const std::vector<std::uint64_t>& qubitIDs) {
  W(qubitIDs);
}

void PauliFrame::WY(const std::vector<std::uint64_t>& qubitIDs) {
  W(qubitIDs);
}

void PauliFrame::WZ(const std::vector<std::uint64_t>& qubitIDs) {
  W(qubitIDs);
}

void PauliFrame::HW(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetXBit(qubitID, xVal);
    SetZBit(qubitID, zVal ^ xVal);
  }
}

void PauliFrame::HWX(const std::vector<std::uint64_t>& qubitIDs) {
  HW(qubitIDs);
}

void PauliFrame::HWY(const std::vector<std::uint64_t>& qubitIDs) {
  HW(qubitIDs);
}

void PauliFrame::HWZ(const std::vector<std::uint64_t>& qubitIDs) {
  HW(qubitIDs);
}

void PauliFrame::HV(const std::vector<std::uint64_t>& qubitIDs) {
  for (std::uint64_t qubitID : qubitIDs) {
    bool xVal = GetXBit(qubitID);
    bool zVal = GetZBit(qubitID);
    SetXBit(qubitID, zVal ^ xVal);
    SetZBit(qubitID, zVal);
  }
}

void PauliFrame::HVX(const std::vector<std::uint64_t>& qubitIDs) {
  HV(qubitIDs);
}

void PauliFrame::HVY(const std::vector<std::uint64_t>& qubitIDs) {
  HV(qubitIDs);
}

void PauliFrame::HVZ(const std::vector<std::uint64_t>& qubitIDs) {
  HV(qubitIDs);
}

void PauliFrame::CNOT(const std::vector<std::uint64_t>& qubitIDs) {
  OperationBatch::ValidatePairs(qubitIDs);
  if (qubitIDs.size() % 2 != 0) {
    throw std::invalid_argument("PauliFrame::CNOT: controlTargets must be pairs");
  }
  for (std::size_t i = 0; i < qubitIDs.size(); i += 2) {
    std::uint64_t controlID = qubitIDs[i];
    std::uint64_t targetID = qubitIDs[i + 1];

    bool xControl = GetXBit(controlID);
    bool zControl = GetZBit(controlID);
    bool xTarget = GetXBit(targetID);
    bool zTarget = GetZBit(targetID);

    SetZBit(controlID, zControl ^ zTarget);
    SetXBit(targetID, xTarget ^ xControl);
  }
}

void PauliFrame::CZ(const std::vector<std::uint64_t>& qubitIDs) {
  if (OperationBatch::ApplySequentiallyIfOverlapping(qubitIDs, 2,
      [this](const auto& occurrence) { CZ(occurrence); })) return;
  if (qubitIDs.size() % 2 != 0) {
    throw std::invalid_argument("PauliFrame::CZ: controlTargets must be pairs");
  }
  std::vector<std::uint64_t> targetIDs;
  targetIDs.reserve(qubitIDs.size() / 2);
  for (std::size_t i = 0; i < qubitIDs.size(); i += 2) {
    targetIDs.push_back(qubitIDs[i + 1]);
  }
  H(targetIDs);
  CNOT(qubitIDs);
  H(targetIDs);
}

void PauliFrame::CY(const std::vector<std::uint64_t>& qubitIDs) {
  if (OperationBatch::ApplySequentiallyIfOverlapping(qubitIDs, 2,
      [this](const auto& occurrence) { CY(occurrence); })) return;
  if (qubitIDs.size() % 2 != 0) {
    throw std::invalid_argument("PauliFrame::CY: controlTargets must be pairs");
  }
  std::vector<std::uint64_t> targetIDs;
  targetIDs.reserve(qubitIDs.size() / 2);
  for (std::size_t i = 0; i < qubitIDs.size(); i += 2) {
    targetIDs.push_back(qubitIDs[i + 1]);
  }
  St(targetIDs);
  CNOT(qubitIDs);
  S(targetIDs);
}

void PauliFrame::XCY(const std::vector<std::uint64_t>& qubitIDs) {
  if (OperationBatch::ApplySequentiallyIfOverlapping(qubitIDs, 2,
      [this](const auto& occurrence) { XCY(occurrence); })) return;
  if (qubitIDs.size() % 2 != 0) {
    throw std::invalid_argument("PauliFrame::XCY: controlTargets must be pairs");
  }
  std::vector<std::uint64_t> controlIDs;
  std::vector<std::uint64_t> targetIDs;
  controlIDs.reserve(qubitIDs.size() / 2);
  targetIDs.reserve(qubitIDs.size() / 2);
  for (std::size_t i = 0; i < qubitIDs.size(); i += 2) {
    controlIDs.push_back(qubitIDs[i]);
    targetIDs.push_back(qubitIDs[i + 1]);
  }
  H(controlIDs);
  St(targetIDs);
  CNOT(qubitIDs);
  S(targetIDs);
  H(controlIDs);
}

void PauliFrame::SWAP(const std::vector<std::uint64_t>& qubitIDs) {
  OperationBatch::ValidatePairs(qubitIDs);
  if (qubitIDs.size() % 2 != 0) {
    throw std::invalid_argument("PauliFrame::SWAP: requires pairs");
  }
  for (std::size_t i = 0; i < qubitIDs.size(); i += 2) {
    std::uint64_t qubitID0 = qubitIDs[i];
    std::uint64_t qubitID1 = qubitIDs[i + 1];

    bool xVal0 = GetXBit(qubitID0);
    bool zVal0 = GetZBit(qubitID0);
    bool xVal1 = GetXBit(qubitID1);
    bool zVal1 = GetZBit(qubitID1);

    SetXBit(qubitID0, xVal1);
    SetZBit(qubitID0, zVal1);
    SetXBit(qubitID1, xVal0);
    SetZBit(qubitID1, zVal0);
  }
}

////////////////////////////////////////////////////////////
/// @brief Streams the stored Pauli frame as one Pauli label per qubit.
///
/// @param os Output stream receiving the frame text.
/// @param frame Pauli frame to print.
/// @return Reference to @p os after writing.
////////////////////////////////////////////////////////////
std::ostream& operator<<(
    std::ostream& os,
    const PauliFrame& frame) {
  os << "PauliFrame for " << frame.numQubits << " qubits:\n";
  for (uint64_t q = 0; q < frame.numQubits; ++q) {
    char p = 'I';
    bool x = frame.GetXBit(q);
    bool z = frame.GetZBit(q);
    if (x && z) p = 'Y'; else if (x) p = 'X'; else if (z) p = 'Z';
    os << "q" << q << ": " << p << "\n";
  }
  return os;
}

PauliFrame::operator std::string() const {
  std::stringstream ss;
  ss << *this;
  return ss.str();
}

uint64_t PauliFrame::GetPackedWordIndex(uint64_t qubitID) const {
  if (qubitID >= numQubits) {
    throw std::invalid_argument("PauliFrame::GetPackedWordIndex: qubitID out of bounds: qubitID = " + std::to_string(qubitID) +
        " not in [0, " + std::to_string(numQubits - 1) + "]");
  }
  return (qubitID >> 6);
}

bool PauliFrame::GetXBit(std::uint64_t qubit) const {
  uint64_t idx = GetPackedWordIndex(qubit);
  uint64_t mask = 1ULL << (qubit & 63ULL);
  return (xBits[idx] & mask) != 0ULL;
}

bool PauliFrame::GetZBit(std::uint64_t qubit) const {
  uint64_t idx = GetPackedWordIndex(qubit);
  uint64_t mask = 1ULL << (qubit & 63ULL);
  return (zBits[idx] & mask) != 0ULL;
}

void PauliFrame::SetXBit(std::uint64_t qubit, bool value) {
  uint64_t idx = GetPackedWordIndex(qubit);
  uint64_t mask = 1ULL << (qubit & 63ULL);
  xBits[idx] = (xBits[idx] & ~mask) | (value ? mask : 0ULL);
}

void PauliFrame::SetZBit(std::uint64_t qubit, bool value) {
  uint64_t idx = GetPackedWordIndex(qubit);
  uint64_t mask = 1ULL << (qubit & 63ULL);
  zBits[idx] = (zBits[idx] & ~mask) | (value ? mask : 0ULL);
}

bool PauliFrame::GetXBit(const QubitCoordinates& qubit) const {
  std::uint64_t qubitID = const_cast<PauliFrame*>(this)->GetQubitID(qubit);
  return GetXBit(qubitID);
}

bool PauliFrame::GetZBit(const QubitCoordinates& qubit) const {
  std::uint64_t qubitID = const_cast<PauliFrame*>(this)->GetQubitID(qubit);
  return GetZBit(qubitID);
}
