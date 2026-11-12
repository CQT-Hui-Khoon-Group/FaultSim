////////////////////////////////////////////////////////////
/// @file test_pauli_frame.cpp
/// @brief Unit tests for the PauliFrame class.
///
/// This file contains a test suite for `PauliFrame` that validates:
/// - Construction and qubit count management
/// - Coordinate→identifier (ID) mapping and dynamic growth
/// - Pauli-bit toggles and single-qubit Clifford inverse pairs
/// - Representative two-qubit operations (CNOT, CZ, CY, XCY, SWAP)
/// - InstructionCycle application path
///
/// Each test is documented to describe what is being verified and why.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include <Simulation/Simulator/PauliFrame.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cstdint>
#include <gtest/gtest.h>

////////////////////////////////////////////////////////////
/// @brief Helper: derives Pauli label from frame's X/Z bits.
///
/// @param frame Pauli frame to inspect.
/// @param qubit Coordinate whose X/Z bits are read.
/// @return `I`, `X`, `Y`, or `Z` for the stored Pauli on @p qubit.
////////////////////////////////////////////////////////////
static char TestPauliFrameGetPauliAt(const PauliFrame& frame, const QubitCoordinates& qubit) {
  bool x = frame.GetXBit(qubit);
  bool z = frame.GetZBit(qubit);
  if (x && z) {
    return 'Y';
  }
  if (x) {
    return 'X';
  }
  if (z) {
    return 'Z';
  }
  return 'I';
}

////////////////////////////////////////////////////////////
/// @brief Toggles a requested Pauli into an initially identity frame entry.
///
/// Uses ToggleX, ToggleY or ToggleZ to produce the requested letter from I.
///
/// @param frame Pauli frame modified in place.
/// @param qubitID Integer qubit coordinate used for the target frame entry.
/// @param pauli Pauli letter to toggle (`I`, `X`, `Y`, or `Z`), ignoring phase.
////////////////////////////////////////////////////////////
static void TestPauliFrameSetPauli(PauliFrame& frame, std::uint64_t qubitID, char pauli) {
  const std::uint16_t q = static_cast<std::uint16_t>(qubitID);
  switch (pauli) {
    case 'I':
      frame.I({qubitID});
      break;
    case 'X':
      frame.ToggleX({QubitCoordinates{q}});
      break;
    case 'Z':
      frame.ToggleZ({QubitCoordinates{q}});
      break;
    case 'Y':
      frame.ToggleY({QubitCoordinates{q}});
      break;
    default:
      FAIL() << "Unsupported Pauli in TestPauliFrameSetPauli: " << pauli;
  }
}

////////////////////////////////////////////////////////////
/// @brief Construction initializes with requested number of qubits.
///
/// Verifies: default ctor uses 1 qubit; explicit ctor uses N; and `GetNumQubits`
/// returns the expected values.
////////////////////////////////////////////////////////////
TEST(PauliFrame, ConstructionAndCount) {
  PauliFrame a;
  EXPECT_EQ(a.GetNumQubits(), 1u);

  PauliFrame b(5);
  EXPECT_EQ(b.GetNumQubits(), 5u);
}

////////////////////////////////////////////////////////////
/// @brief Coordinate mapping via public application programming interface (API) grows storage and targets correctly.
///
/// Verifies: applying operations using `QubitCoordinates` maps coordinates to
/// internal IDs implicitly and grows storage when new coordinates appear. Also
/// verifies that repeated use of the same coordinates targets the same logical
/// qubit consistently.
////////////////////////////////////////////////////////////
TEST(PauliFrame, CoordinateMappingAndGrowth) {
  PauliFrame f(2);

  f.ToggleX({{0}});

  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X');
  InstructionCycle ic1{{"X", {{0}}}};
  f.ApplyInstructionCycle(ic1);
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X');

  // Apply H to the same coordinate {0} -> X maps to Z
  InstructionCycle ic2{{"H", {{0}}}};
  f.ApplyInstructionCycle(ic2);
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z');

  // Apply Z to a different coordinate {1}; qubit 0 unchanged
  f.ToggleZ({{1}});
  InstructionCycle ic3{{"Z", {{1}}}};
  f.ApplyInstructionCycle(ic3);
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z');
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'Z');

  // Introduce a new coordinate {2}; frame should grow as needed
  f.ToggleY({{2}});
  InstructionCycle ic4{{"X", {{2}}}};
  f.ApplyInstructionCycle(ic4);
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{2}), 'Y');
  EXPECT_GE(f.GetNumQubits(), 3u);
}

////////////////////////////////////////////////////////////
/// @brief Checks that one new coordinate grows a full frame by exactly one qubit.
///
/// Verifies: filling a ten-qubit frame assigns IDs in order without growth, and the next new coordinate receives
/// the next ID and grows the frame to eleven qubits, the size proportional growth would overshoot.
////////////////////////////////////////////////////////////
TEST(PauliFrame, NewCoordinateGrowsFullFrameByOneQubit) {
  constexpr std::uint16_t FULL_FRAME_QUBITS = 10;
  PauliFrame frame(FULL_FRAME_QUBITS);
  for (std::uint16_t q = 0; q < FULL_FRAME_QUBITS; ++q) {
    EXPECT_EQ(frame.GetQubitID(QubitCoordinates{q}), q);
  }
  EXPECT_EQ(frame.GetNumQubits(), FULL_FRAME_QUBITS);
  EXPECT_EQ(frame.GetQubitID(QubitCoordinates{FULL_FRAME_QUBITS}), FULL_FRAME_QUBITS);
  EXPECT_EQ(frame.GetNumQubits(), FULL_FRAME_QUBITS + 1U);
}

////////////////////////////////////////////////////////////
/// @brief Single-qubit operations map Pauli letters as expected.
///
/// Verifies: representative gates (X, Z, Y via composition, H, S, St,
/// SqrtX/SqrtXt) produce correct bit transforms reflected in letters.
////////////////////////////////////////////////////////////
TEST(PauliFrame, SingleQubitOpsBasic) {
  PauliFrame f(1);

  f.ToggleX({{0}});
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X') << "Apply X\n";

  f.ToggleZ({{0}});
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Y') << "Apply Z\n";  // XZ = Y

  // Another Z returns to X
  f.ToggleZ({{0}});
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X') << "Apply Z\n";

  // H swaps X/Z: X -> Z
  f.H({0});
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z') << "Apply H\n";

  // S: Z ^= X, with Z-only unchanged; start from Z -> still Z
  f.S({0});
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z') << "Apply S\n";

  // St: Z ^= X; from Z -> Z
  f.St({0});
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z') << "Apply St\n";

  // SqrtX = HSH; from Z -> X -> Y -> Y
  f.SqrtX({0});
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Y') << "Apply SqrtX\n";

  // SqrtXt = HStH; from Y -> Y -> X -> Z
  f.SqrtXt({0});
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z') << "Apply SqrtXt\n";
}

////////////////////////////////////////////////////////////
/// @brief Single-qubit inverse pairs restore the original frame letters.
///
/// Verifies: op followed by its inverse (from INVERSE_CLIFFORD_OPERATIONS)
/// returns the frame letters to initial setting over inputs I, X, Y, Z.
////////////////////////////////////////////////////////////
TEST(PauliFrame, SingleQubitInversePairs) {
  const std::vector<char> seeds = {'I', 'X', 'Y', 'Z'};
  for (const auto& [op, inv] : INVERSE_CLIFFORD_OPERATIONS) {
    if (TWO_QUBIT_OPERATIONS.contains(op)) {
      continue;
    }

    for (char seed : seeds) {
      PauliFrame f(1);
      TestPauliFrameSetPauli(f, 0, seed);

      InstructionCycle ic1{{op, {{0}}}};
      InstructionCycle ic2{{inv, {{0}}}};
      f.ApplyInstructionCycle(ic1);
      f.ApplyInstructionCycle(ic2);

      EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), seed)
          << "Failed for op=" << op << " inv=" << inv << " seed=" << seed;
    }
  }
}

////////////////////////////////////////////////////////////
/// @brief Two-qubit operations basic action checks.
///
/// Verifies: CNOT toggles X on target when X is on control; Z on target
/// toggles Z on control. CZ/CY/XCY and SWAP behave consistently on letters.
////////////////////////////////////////////////////////////
TEST(PauliFrame, TwoQubitOpsBasic) {
  // CNOT: X_c -> X_c X_t ; Z_t -> Z_c Z_t
  {
    PauliFrame f(2);
    TestPauliFrameSetPauli(f, 0, 'X');
    TestPauliFrameSetPauli(f, 1, 'I');
    InstructionCycle ic1{{"CNOT", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic1);
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X');
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'X');
  }
  {
    PauliFrame f(2);
    TestPauliFrameSetPauli(f, 1, 'Z');
    InstructionCycle ic1{{"CNOT", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic1);
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z');
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'Z');
  }

  // SWAP: swap letters
  {
    PauliFrame f(2);
    TestPauliFrameSetPauli(f, 0, 'Y');
    TestPauliFrameSetPauli(f, 1, 'Z');
    InstructionCycle ic1{{"SWAP", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic1);
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z');
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'Y');
  }

  // CZ self-inverse
  {
    PauliFrame f(2);
    TestPauliFrameSetPauli(f, 0, 'X');
    TestPauliFrameSetPauli(f, 1, 'I');
    InstructionCycle ic1{{"CZ", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic1);
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X');
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'Z');
    InstructionCycle ic2{{"CZ", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic2);
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X');
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'I');
  }

  // CY self-inverse
  {
    PauliFrame f(2);
    TestPauliFrameSetPauli(f, 0, 'X');
    TestPauliFrameSetPauli(f, 1, 'I');
    InstructionCycle ic1{{"CY", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic1);
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X');
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'Y');
    InstructionCycle ic2{{"CY", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic2);
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X');
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'I');
  }

  // XCY self-inverse
  {
    PauliFrame f(2);
    TestPauliFrameSetPauli(f, 0, 'X');
    TestPauliFrameSetPauli(f, 1, 'X');
    InstructionCycle ic1{{"XCY", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic1);
    InstructionCycle ic2{{"XCY", {{0}, {1}}}};
    f.ApplyInstructionCycle(ic2);
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'X');
    EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'X');
  }
}

////////////////////////////////////////////////////////////
/// @brief ApplyInstructionCycle with coordinate mapping.
///
/// Verifies: Applying a cycle using `QubitCoordinates` triggers coordinate→ID
/// mapping and performs the requested operations.
////////////////////////////////////////////////////////////
TEST(PauliFrame, ApplyInstructionCycleCoordinates) {
  PauliFrame f(2);
  TestPauliFrameSetPauli(f, 0, 'X');
  TestPauliFrameSetPauli(f, 1, 'Z');
  InstructionCycle cycle{{"H", {{0}}}, {"S", {{1}}}};
  f.ApplyInstructionCycle(cycle);
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{0}), 'Z');
  EXPECT_EQ(TestPauliFrameGetPauliAt(f, QubitCoordinates{1}), 'Z');
}

////////////////////////////////////////////////////////////
/// @brief RGHZ3 templated Greenberger-Horne-Zeilinger (GHZ) preparation on PauliFrame coordinates.
////////////////////////////////////////////////////////////
TEST(PauliFrame, Rghz3SingleGroup) {
  PauliFrame f(3);
  EXPECT_NO_THROW(f.ApplyOperation("RGHZ3", {{0}, {1}, {2}}));
}

////////////////////////////////////////////////////////////
/// @brief RGHZ3 on two disjoint three-qubit groups.
////////////////////////////////////////////////////////////
TEST(PauliFrame, Rghz3TwoGroups) {
  PauliFrame f(6);
  EXPECT_NO_THROW(f.ApplyOperation("RGHZ3", {{0}, {1}, {2}, {3}, {4}, {5}}));
}

////////////////////////////////////////////////////////////
/// @brief Checks Pauli-Y frame multiplication for each existing local Pauli.
////////////////////////////////////////////////////////////
TEST(PauliFrameToggleY, ToggleYMultipliesEveryExistingPauli) {
  for (const char initial : {'I', 'X', 'Y', 'Z'}) {
    SCOPED_TRACE(initial);
    PauliFrame frame(1);
    if (initial == 'X' || initial == 'Y') {
      frame.ToggleX({{0}});
    }
    if (initial == 'Z' || initial == 'Y') {
      frame.ToggleZ({{0}});
    }
    const bool x = frame.GetXBit(QubitCoordinates{0});
    const bool z = frame.GetZBit(QubitCoordinates{0});
    frame.ToggleY({{0}});
    EXPECT_EQ(frame.GetXBit(QubitCoordinates{0}), !x);
    EXPECT_EQ(frame.GetZBit(QubitCoordinates{0}), !z);
    frame.ToggleY({{0}});
    EXPECT_EQ(frame.GetXBit(QubitCoordinates{0}), x);
    EXPECT_EQ(frame.GetZBit(QubitCoordinates{0}), z);
  }
}

////////////////////////////////////////////////////////////
/// @brief Checks Pauli-Y frame updates on both sides of a packed-word boundary.
////////////////////////////////////////////////////////////
TEST(PauliFrameToggleY, ToggleYCrossesPackedWordBoundary) {
  PauliFrame frame(130);
  for (std::uint16_t q : {63, 64, 127, 128}) {
    frame.ToggleX({{q}});
    frame.ToggleY({{q}});
    EXPECT_FALSE(frame.GetXBit(QubitCoordinates{q}));
    EXPECT_TRUE(frame.GetZBit(QubitCoordinates{q}));
  }
}
