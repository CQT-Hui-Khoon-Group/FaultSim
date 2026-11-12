////////////////////////////////////////////////////////////
/// @file PauliFrame.hpp
/// @brief Lightweight Pauli-frame representation and Clifford evolution utilities.
///
/// This file declares the PauliFrame class, a compact representation that tracks
/// pending single-qubit Pauli corrections and updates them under Clifford circuits.
/// It mirrors the coordinate-mapping and operation surface of StabilizerState but
/// omits tableau, cycle index, and measurement register. This is intended for fast
/// Pauli frame propagation in error-tracking simulations within FaultSim.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef PAULI_FRAME_HPP
#define PAULI_FRAME_HPP

#include <Simulation/Utility/Utility.hpp>

#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

////////////////////////////////////////////////////////////
/// @class PauliFrame
/// @brief Compact representation of an n-qubit Pauli frame.
///
/// The frame stores, for each qubit, two boolean bits (x,z) indicating the
/// local Pauli correction: I(0,0), X(1,0), Z(0,1), Y(1,1). Global phases are
/// irrelevant for frame tracking and therefore ignored.
/// Batched targets are ordered occurrences; overlapping pairs are conjugated sequentially.
/// It is an internal helper, not a backend: `Simulators` does not accept it.
////////////////////////////////////////////////////////////
class PauliFrame {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an empty Pauli frame with a given number of qubits.
    ///
    /// @param numQubits Number of tracked qubits (default 1).
    ////////////////////////////////////////////////////////////
    PauliFrame(uint64_t numQubits = 1);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of qubits in the frame.
    ///
    /// @return The number of qubits in the frame.
    ////////////////////////////////////////////////////////////
    uint64_t GetNumQubits() const;

    ////////////////////////////////////////////////////////////
    /// @brief Applies a full instruction cycle expressed with qubit coordinates.
    ///
    /// @param instructionCycle Mapping from operation label to target qubit coordinates.
    ////////////////////////////////////////////////////////////
    void ApplyInstructionCycle(const InstructionCycle& instructionCycle);

    ////////////////////////////////////////////////////////////
    /// @brief Applies an operation to the specified qubit coordinates.
    ///
    /// Supported operations mirror the Clifford set in StabilizerState:
    /// - Single-qubit: I, X, Y, Z, H, HX, HY, HZ, V, VX, VY, VZ, W, WX, WY, WZ,
    ///                  HW, HWX, HWY, HWZ, HV, HVX, HVY, HVZ, S, St, SqrtX, SqrtXt
    /// - Two-qubit: CNOT (controlled-NOT), CX, CZ, CY, XCY, SWAP
    /// - Templated: RGHZ2..RGHZ9 and two-qubit channel layouts whose constituent
    ///   operations are supported. Measurement and reset primitives are not supported.
    ///
    /// @param operation Operation label (case-sensitive).
    /// @param qubits Batched target coordinates; two-qubit gates require an even
    ///               count. Empty input returns without validating the operation label.
    /// @throws std::invalid_argument If @p operation is not a supported label, or a two-qubit or templated operation
    ///         receives a malformed target list.
    ////////////////////////////////////////////////////////////
    void ApplyOperation(const std::string& operation, const std::vector<QubitCoordinates>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies a cached circuit template to consecutive groups of qubits.
    ///
    /// @param templateCircuit Layout with relative indices `{0}`..`{numQubits-1}`.
    /// @param numQubits Qubits per template instance.
    /// @param qubits Target coordinates; length must be divisible by `numQubits`.
    /// @throws std::invalid_argument If @p numQubits is zero or the size of @p qubits is not a multiple of it.
    ////////////////////////////////////////////////////////////
    void ApplyTemplatedOperation(
        const CircuitLayout& templateCircuit,
        std::uint16_t numQubits,
        const std::vector<QubitCoordinates>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Adds qubits to the frame by count.
    ///
    /// @param additionalQubits Number of additional qubits to add.
    ////////////////////////////////////////////////////////////
    void AddQubits(std::uint64_t additionalQubits);

    ////////////////////////////////////////////////////////////
    /// @brief Adds qubits to the frame by coordinates.
    ///
    /// Accepts any standard-like container whose first template parameter is
    /// `QubitCoordinates`, e.g., `std::vector<QubitCoordinates>`,
    /// `std::set<QubitCoordinates>`, `QubitSet`, etc.
    /// Implemented in `PauliFrame.tpp`.
    ///
    /// @tparam Container A template taking element type first, followed by args.
    /// @tparam Args Additional container template parameters (allocator, hasher...).
    /// @param qubits The qubits to add, if not already in the frame.
    ////////////////////////////////////////////////////////////
    template <template <class...> class Container, class... Args>
    void AddQubits(const Container<QubitCoordinates, Args...>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Overloaded stream insertion for debugging.
    ///
    /// @param os The output stream.
    /// @param frame The Pauli frame to insert.
    /// @return The output stream.
    ////////////////////////////////////////////////////////////
    friend std::ostream& operator<<(std::ostream& os, const PauliFrame& frame);

    ////////////////////////////////////////////////////////////
    /// @brief Overloaded operator to convert the Pauli frame to a string.
    ///
    /// @return The Pauli frame as a string.
    ////////////////////////////////////////////////////////////
    operator std::string() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the X bit for the specified qubit by coordinates.
    ///
    /// An unknown coordinate is registered and storage may grow despite this method being const.
    ///
    /// @param qubit Qubit coordinates to inspect.
    /// @return True if X bit is set; false otherwise.
    ////////////////////////////////////////////////////////////
    bool GetXBit(const QubitCoordinates& qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the Z bit for the specified qubit by coordinates.
    ///
    /// An unknown coordinate is registered and storage may grow despite this method being const.
    ///
    /// @param qubit Qubit coordinates to inspect.
    /// @return True if Z bit is set; false otherwise.
    ////////////////////////////////////////////////////////////
    bool GetZBit(const QubitCoordinates& qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the internal identifier (ID) for given qubit coordinates, creating one if absent.
    ///
    /// If the coordinate has not been seen before, a new ID is assigned; a frame
    /// too small for that ID grows by exactly the missing qubits.
    ///
    /// @param coords The qubit coordinates to resolve.
    /// @return The linear qubit ID corresponding to coords (non-negative, stable index).
    ////////////////////////////////////////////////////////////
    std::uint64_t GetQubitID(const QubitCoordinates& coords);

    ////////////////////////////////////////////////////////////
    /// @brief Returns internal IDs for a list of coordinates, creating any missing entries.
    ///
    /// Applies GetQubitID to each coordinate in order and returns the resulting IDs.
    ///
    /// @param coordsVec The list of qubit coordinates to resolve.
    /// @return Vector of linear qubit IDs.
    ////////////////////////////////////////////////////////////
    std::vector<std::uint64_t> GetQubitIDs(const std::vector<QubitCoordinates>& coordsVec);

    ////////////////////////////////////////////////////////////
    /// @brief Toggles the X bit for the specified qubit by coordinates.
    ///
    /// @param qubits Qubit coordinates whose X-frame bits are toggled.
    ////////////////////////////////////////////////////////////
    void ToggleX(const std::vector<QubitCoordinates>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Toggles the Z bit for the specified qubit by coordinates.
    ///
    /// @param qubits Qubit coordinates whose Z-frame bits are toggled.
    ////////////////////////////////////////////////////////////
    void ToggleZ(const std::vector<QubitCoordinates>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies the Pauli-frame Y update for the specified qubits.
    ///
    /// Replaces each tracked bit pair `(x,z)` with `(!x,!z)`, multiplying the frame by Y up to phase.
    ///
    /// @param qubits Qubit coordinates whose frame bits are updated.
    ////////////////////////////////////////////////////////////
    void ToggleY(const std::vector<QubitCoordinates>& qubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies identity (I) to qubits (no-op on frame).
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void I(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-X to qubits as a frame no-op.
    ///
    /// Conjugating a tracked Pauli frame by a Pauli operation changes only the
    /// ignored global phase, so the stored `(x,z)` bits are unchanged.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void X(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-Y to qubits as a frame no-op.
    ///
    /// Conjugating a tracked Pauli frame by a Pauli operation changes only the
    /// ignored global phase, so the stored `(x,z)` bits are unchanged.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void Y(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-Z to qubits as a frame no-op.
    ///
    /// Conjugating a tracked Pauli frame by a Pauli operation changes only the
    /// ignored global phase, so the stored `(x,z)` bits are unchanged.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void Z(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Hadamard (H): swaps X and Z bits.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void H(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies Phase (S): Z ^= X per qubit.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void S(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies inverse Phase (St): Z ^= X per qubit.
    ///
    /// This has the same bit-level effect as `S` because global phase is not
    /// tracked in the Pauli frame.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void St(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies the square-root of X (SqrtX) Clifford.
    ///
    /// Bit effect (phase ignored): X ^= Z; Z unchanged.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void SqrtX(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies the inverse square-root of X (SqrtXt) Clifford.
    ///
    /// Bit effect (phase ignored): X ^= Z; Z unchanged (same as SqrtX on bits).
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void SqrtXt(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies V single-qubit Clifford (matches StabilizerState::V mapping).
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void V(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies W single-qubit Clifford (matches StabilizerState::W mapping).
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void W(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HX variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HX(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HY variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HY(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HZ variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HZ(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies VX variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void VX(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies VY variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void VY(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies VZ variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void VZ(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies WX variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void WX(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies WY variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void WY(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies WZ variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void WZ(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HW variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HW(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HWX variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HWX(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HWY variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HWY(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HWZ variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HWZ(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HV variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HV(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HVX variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HVX(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HVY variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HVY(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies HVZ variant Clifford.
    ///
    /// @param qubitIDs Backend qubit IDs to apply the operation to.
    ////////////////////////////////////////////////////////////
    void HVZ(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies CNOT to the specified qubit IDs.
    ///
    /// @param qubitIDs Backend qubit IDs grouped as control-target pairs.
    ////////////////////////////////////////////////////////////
    void CNOT(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies CZ to the specified qubit IDs.
    ///
    /// @param qubitIDs Backend qubit IDs grouped as control-target pairs.
    ////////////////////////////////////////////////////////////
    void CZ(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies CY to the specified qubit IDs.
    ///
    /// @param qubitIDs Backend qubit IDs grouped as control-target pairs.
    ////////////////////////////////////////////////////////////
    void CY(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies XCY to the specified qubit IDs.
    ///
    /// @param qubitIDs Backend qubit IDs grouped as control-target pairs.
    ////////////////////////////////////////////////////////////
    void XCY(const std::vector<std::uint64_t>& qubitIDs);

    ////////////////////////////////////////////////////////////
    /// @brief Applies SWAP to the specified qubit IDs.
    ///
    /// @param qubitIDs Backend qubit IDs grouped as swap pairs.
    ////////////////////////////////////////////////////////////
    void SWAP(const std::vector<std::uint64_t>& qubitIDs);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Returns the X bit for the specified qubit.
    ///
    /// @param qubit The qubit to get the X bit for.
    /// @return The X bit for the specified qubit.
    ////////////////////////////////////////////////////////////
    bool GetXBit(std::uint64_t qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the Z bit for the specified qubit.
    ///
    /// @param qubit The qubit to get the Z bit for.
    /// @return The Z bit for the specified qubit.
    ////////////////////////////////////////////////////////////
    bool GetZBit(std::uint64_t qubit) const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the packed 64-bit word index for a given qubit ID.
    ///
    /// @param qubitID The linear qubit ID.
    /// @return Index of the packed word containing this qubit's bit.
    /// @throws std::invalid_argument If @p qubitID is not below the frame's qubit count.
    ////////////////////////////////////////////////////////////
    uint64_t GetPackedWordIndex(uint64_t qubitID) const;

    ////////////////////////////////////////////////////////////
    /// @brief Sets the X bit for the specified qubit.
    ///
    /// @param qubit The qubit to set the X bit for.
    /// @param value The value to set the X bit to.
    ////////////////////////////////////////////////////////////
    void SetXBit(std::uint64_t qubit, bool value);

    ////////////////////////////////////////////////////////////
    /// @brief Sets the Z bit for the specified qubit.
    ///
    /// @param qubit The qubit to set the Z bit for.
    /// @param value The value to set the Z bit to.
    ////////////////////////////////////////////////////////////
    void SetZBit(std::uint64_t qubit, bool value);

    ////////////////////////////////////////////////////////////
    /// @brief Number of qubits represented by the frame storage.
    ////////////////////////////////////////////////////////////
    uint64_t numQubits;

    ////////////////////////////////////////////////////////////
    /// @brief Number of 64-bit words needed to store one X/Z bit plane.
    ////////////////////////////////////////////////////////////
    uint64_t packed64Cols;

    ////////////////////////////////////////////////////////////
    /// @brief Packed X bit plane for all tracked qubits.
    ////////////////////////////////////////////////////////////
    std::vector<uint64_t> xBits;

    ////////////////////////////////////////////////////////////
    /// @brief Packed Z bit plane for all tracked qubits.
    ////////////////////////////////////////////////////////////
    std::vector<uint64_t> zBits;

    ////////////////////////////////////////////////////////////
    /// @brief Mapping from qubit coordinates to internal linear IDs.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<QubitCoordinates, std::uint64_t, ProjectHash<QubitCoordinates>> qubitCoordinateToID;

    ////////////////////////////////////////////////////////////
    /// @brief Reverse mapping from internal linear IDs to qubit coordinates.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<std::uint64_t, QubitCoordinates> qubitIDToCoordinate;
};

#include "PauliFrame.tpp"

#endif  // PAULI_FRAME_HPP
