////////////////////////////////////////////////////////////
/// @file None.hpp
/// @brief Defines the None class for quantum circuit simulation.
///
/// This file contains the definition of the None class, which implements
/// a trivial encoding where logical operations are executed directly without decoding
/// or correction. Missing idle operations in each circuit-body cycle are represented
/// explicitly as identities, making them available to the selected noise localization.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef NONE_HPP
#define NONE_HPP

#include <Simulation/Encoding/EncodingBase.hpp>
#include <Simulation/Numerics/FidelityFitting.hpp>

////////////////////////////////////////////////////////////
/// @class None
/// @brief Implements a trivial encoding where the encoded circuit directly implements the logical circuit.
///
/// This class provides a "no encoding" option where no encoding is applied to the logical circuit.
/// Logical operations are passed through directly as physical operations. This is useful for
/// simulating raw logical circuits without any form of protection or redundancy.
/// Inactive logical qubits receive explicit identity operations within existing body cycles;
/// this preserves the ideal circuit action and depth while exposing idle noise locations.
////////////////////////////////////////////////////////////
class None : public EncodingBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Gets the encoding's configured-estimator fidelity model and paired uncertainty.
    ///
    /// Uses the bounded stretched model with large-fault fidelity 0 (GetBoundedStretchedFidelityPredictor()).
    ///
    /// @param args Normalized encoding arguments.
    /// @param request Constituent estimator observations and structural fit metadata.
    /// @return Owned predictor and cross-k paired uncertainty draws.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(const std::string& args, const FidelityFitRequest& request);

    ////////////////////////////////////////////////////////////
    /// @copydoc EncodingBase::TraceFaultConfiguration
    ////////////////////////////////////////////////////////////
    CircuitExecutionTrace TraceFaultConfiguration(
        const std::string& circuitConfig,
        const SampledFaultConfiguration& faults,
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier,
        std::optional<std::uint64_t> seed = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Construct with identifier (e.g., "None").
    ///
    /// @param encodingArgs Text inside the None parentheses, usually empty (no arguments allowed).
    /// @param simulatorIdentifier Quantum simulator backend identifier (see Simulator).
    ////////////////////////////////////////////////////////////
    None(const std::string& encodingArgs, const std::string& simulatorIdentifier = "StabilizerState");

    ////////////////////////////////////////////////////////////
    /// @brief Default destructor for the None encoding.
    ////////////////////////////////////////////////////////////
    ~None() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Runs the None encoding with the given noise and decoding.
    ///
    /// Executes the logical circuit directly (no encoding). With noisy terminal measurement,
    /// outcomes are checked against the observable row: an empty observable means fidelity to the
    /// prepared initialization (sign from `initialization`); otherwise the sign is taken from
    /// `observable`. Noiseless fidelity readout applies the inverse body before measuring;
    /// noiseless Pauli readout peeks the expectation directly. Pauli expectations are converted
    /// into probabilities for the observable's signed eigenspace.
    ///
    /// @param noise Fault localization and sampling used to draw a fault configuration and trial
    ///        weight for evolving the (pass-through) encoded circuit.
    /// @param decoding Unused for None; retained for `EncodingBase::Run` interface consistency.
    /// @param simulatorIdentifier Backend used for direct logical-circuit evolution.
    /// @return Accepted trial data keyed by decoder then circuit/observable configuration (always
    ///         the native entry for None); the rejected map is empty.
    ////////////////////////////////////////////////////////////
    EncodingRunResult Run(Noise& noise, Decoding& decoding, const std::string& simulatorIdentifier = "StabilizerState")
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Builds the None-encoded circuit batches from `logicalCircuit`.
    ///
    /// Logical gates are copied into `encodedCircuit`. Each existing body cycle receives an
    /// explicit identity for every inactive logical qubit, preserving existing operations and
    /// identities without adding cycles or modifying `logicalCircuit`. Noise on these identities
    /// is determined by the selected localization.
    ///
    /// When `noisyInitalization` is set, the leading initialization cycle is isolated as its own
    /// batch. When `noisyObservables` is set, the trailing measurement cycle is isolated. Neither
    /// isolated section receives idle padding. Otherwise, fidelity layouts use the inverse padded
    /// body plus terminal measurements; its identities remain noiseless and preserve the ideal
    /// inverse action. Ideal Pauli layouts are empty and @c Run peeks on the post-body state.
    ///
    /// @param noise Reserved for parity with `EncodingBase::EncodeCircuit`; unused for None.
    ////////////////////////////////////////////////////////////
    void EncodeCircuit(Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Prepares the logical stabilizer state for the requested initialization label.
    ///
    /// Applies the register-wide preparation implied by `initializationState` on the logical qubit
    /// register (identity for `+Z`). Used when logical initialization is not treated as noisy.
    ///
    /// @param initializationState Coordinate-to-axis/sign map; omitted qubits remain in +Z.
    /// @param noise Reserved for parity with `EncodingBase::EncodeState`; unused for None.
    /// @param simulatorIdentifier Backend used to allocate the logical state.
    /// @return Prepared state on `logicalQubits.size()` qubits using the requested backend.
    ////////////////////////////////////////////////////////////
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;

    ////////////////////////////////////////////////////////////
    /// @brief Clone implementation
    ///
    /// @return A unique pointer to a copy of the None object.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Normalize argument format (no args for None)
    ///
    /// @param encodingArgs The arguments for the None encoding.
    /// @return The normalized argument format.
    /// @throws std::invalid_argument If arguments are nonempty.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& encodingArgs);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Shared production/diagnostic execution; recording is compiled out for production.
    ///
    /// @param noise Configured noise model and localized channel schedule.
    /// @param decoding Configured decoders and their execution context.
    /// @param simulatorIdentifier Simulation backend identifier.
    /// @param trace Optional execution trace populated by the recording specialization.
    /// @return Accepted and rejected trial contributions indexed by decoder and circuit.
    ////////////////////////////////////////////////////////////
    template <bool recordExecution>
    EncodingRunResult RunImpl(
        Noise& noise,
        Decoding& decoding,
        const std::string& simulatorIdentifier,
        CircuitExecutionTrace* trace);
};

#endif  // NONE_HPP
