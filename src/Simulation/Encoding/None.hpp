////////////////////////////////////////////////////////////
/// @file None.hpp
/// @brief Defines the None class for quantum circuit simulation.
///
/// This file contains the definition of the None class, which implements
/// a trivial encoding where no encoding is applied. The logical circuit is directly
/// used as the encoded circuit without modification, and no decoding or correction
/// is performed.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NONE_HPP
#define NONE_HPP

#include <Simulation/Encoding/EncodingBase.hpp>

////////////////////////////////////////////////////////////
/// @class None
/// @brief Implements a trivial encoding where the encoded circuit directly implements the logical circuit.
///
/// This class provides a "no encoding" option where no encoding is applied to the logical circuit.
/// Logical operations are passed through directly as physical operations. This is useful for
/// simulating raw logical circuits without any form of protection or redundancy.
////////////////////////////////////////////////////////////
class None : public EncodingBase {
  public:
    ///////////////////////////////////////////
    /// @brief Construct with identifier (e.g., "None").
    ///
    /// @param encodingArgs Text inside the None parentheses, usually empty (no arguments allowed).
    /// @param simulatorIdentifier Quantum simulator backend (@c StabilizerState, @c StateVector, @c DensityMatrix).
    ///////////////////////////////////////////
    None(
        const std::string& encodingArgs,
        const std::string& simulatorIdentifier = "StabilizerState");

    ///////////////////////////////////////////
    /// @brief Defaulted destructor
    ///////////////////////////////////////////
    ~None() = default;

    ///////////////////////////////////////////
    /// @brief Runs the None encoding with the given noise and decoding.
    ///
    /// Executes the logical circuit directly (no encoding). With noisy terminal measurement,
    /// outcomes are checked against the observable row: an empty observable means fidelity to the
    /// prepared initialization (sign from `initialization`); otherwise the sign is taken from
    /// `observable`. With noiseless readout, an ideal appended measurement uses the same rule
    /// to choose basis and expected eigenvalue sign.
    ///
    /// @param noise Fault localization and sampling used to draw a fault configuration and trial
    ///        weight for evolving the (pass-through) encoded circuit.
    /// @param decoding Unused for None; retained for `EncodingBase::Run` interface consistency.
    /// @param simulatorIdentifier Backend used for direct logical-circuit evolution.
    /// @return Trial data keyed by decoder id then circuit/observable configuration (always the
    ///         native decoder entry for None).
    ///////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, TrialData>> Run(
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier = "StabilizerState") override;

    ///////////////////////////////////////////
    /// @brief Builds the None-encoded circuit batches from `logicalCircuit`.
    ///
    /// Logical gates are copied into `encodedCircuit` unchanged (identity encoding). When
    /// `noisyInitalization` is set, the leading initialization cycle is isolated as its own batch.
    /// When `noisyObservables` is set, the trailing measurement cycle is isolated. Otherwise,
    /// fidelity layouts use inverse body plus terminal measurements; ideal Pauli layouts are empty
    /// and @c Run peeks on the post-body state.
    ///
    /// @param noise Reserved for parity with `EncodingBase::EncodeCircuit`; unused for None.
    ///////////////////////////////////////////
    void EncodeCircuit(
        Noise& noise) override;

    ///////////////////////////////////////////
    /// @brief Prepares the logical stabilizer state for the requested initialization label.
    ///
    /// Applies the register-wide preparation implied by `initializationState` on the logical qubit
    /// register (identity for `+Z`). Used when logical initialization is not treated as noisy.
    ///
    /// @param initializationState Pauli eigenstate label (e.g. "+Z", "+X", "-Z").
    /// @param noise Reserved for parity with `EncodingBase::EncodeState`; unused for None.
    /// @param simulatorIdentifier Backend used to allocate the logical state.
    /// @return Stabilizer state on `logicalQubits.size()` qubits after preparation.
    ///////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ///////////////////////////////////////////
    /// @brief Clone implementation
    ///
    /// @return A unique pointer to a copy of the None object.
    ///////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override;

    ///////////////////////////////////////////
    /// @brief Normalize argument format (no args for None)
    ///
    /// @param encodingArgs The arguments for the None encoding.
    /// @return The normalized argument format.
    ///////////////////////////////////////////
    static std::string NormalizeArgumentFormat(
        const std::string& encodingArgs);
};

#endif  // NONE_HPP
