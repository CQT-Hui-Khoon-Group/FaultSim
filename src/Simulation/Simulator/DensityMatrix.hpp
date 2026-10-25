////////////////////////////////////////////////////////////
/// @file DensityMatrix.hpp
/// @brief Density-matrix quantum simulator backed by QuEST.
///
/// Implements mixed-state evolution, measurement and observables using QuEST
/// density registers. Kraus channels act directly on the state, while the common
/// simulator interface supplies circuit execution and seeded measurement control.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef DENSITY_MATRIX_HPP
#define DENSITY_MATRIX_HPP

#include <Simulation/Simulator/SimulatorBase.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <quest.h>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

class Noise;

////////////////////////////////////////////////////////////
/// @class DensityMatrix
/// @brief @f$n@f$-qubit density-matrix simulator using QuEST.
///
/// Supports the stabilizer-aligned gate set via @c SimulatorBase virtual gates and full CPTP
/// noise via Kraus maps from @c ChannelBase. Construction calls @c initQuESTEnv when needed; the register
/// is destroyed in the destructor without finalizing the global QuEST environment.
////////////////////////////////////////////////////////////
class DensityMatrix : public SimulatorBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an @f$n@f$-qubit zero density matrix @f$|0\rangle\langle 0|@f$.
    ///
    /// @param numQubits Number of qubits in the QuEST density register.
    /// @param rng Random engine used for measurement sampling.
    ////////////////////////////////////////////////////////////
    DensityMatrix(uint64_t numQubits = 1, std::mt19937 rng = std::mt19937(std::random_device{}()));

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor (clones the QuEST register, bookkeeping, and RNG state).
    ///
    /// Call @c ReseedMeasurementRNG when the copy represents a statistically independent trial.
    ///
    /// @param other State to copy.
    ////////////////////////////////////////////////////////////
    DensityMatrix(const DensityMatrix& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment (clones the QuEST register; does not alias @p other).
    ///
    /// @param other State to copy from.
    /// @return Reference to this object.
    ////////////////////////////////////////////////////////////
    DensityMatrix& operator=(const DensityMatrix& other);

    ////////////////////////////////////////////////////////////
    /// @brief Destructor; destroys the QuEST density register.
    ////////////////////////////////////////////////////////////
    ~DensityMatrix();

    ////////////////////////////////////////////////////////////
    /// @brief Returns an owning copy of this density-matrix backend.
    ///
    /// @return New density-matrix backend with copied state and bookkeeping.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<SimulatorBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reseeds this density matrix's measurement-randomness stream.
    ///
    /// @param seed Optional explicit seed; omit it to use fresh entropy.
    ////////////////////////////////////////////////////////////
    void ReseedMeasurementRNG(std::optional<std::uint64_t> seed = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of qubits in the QuEST register.
    ///
    /// @return @c qureg.numQubits after construction.
    ////////////////////////////////////////////////////////////
    uint64_t GetNumQubits() const override;

    // Expose inherited overloads; their contracts are documented in SimulatorBase.
    using SimulatorBase::Evolve;

    ////////////////////////////////////////////////////////////
    /// @brief Executes prepared cycles with direct localized noise channels.
    ///
    /// @param circuit Prepared instructions with a compatible backend and mapping.
    /// @param faultConfiguration Ignored by this direct QuEST backend.
    /// @param noise Localized channels applied at scheduled pre/post-cycle positions.
    ////////////////////////////////////////////////////////////
    void Evolve(const PreparedCircuit& circuit, const SampledFaultConfiguration& faultConfiguration, const Noise& noise)
        override;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves circuits and applies localized channel noise.
    ///
    /// @param instructionCycleCircuits Circuit layouts to execute.
    /// @param faultConfiguration Ignored by this direct QuEST backend.
    /// @param noise Active noise model (localization schedule + channels).
    ////////////////////////////////////////////////////////////
    void Evolve(
        const std::vector<CircuitLayout>& instructionCycleCircuits,
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves one layout with localized channels before and after each cycle.
    ///
    /// Each cycle advances both the execution and noise-schedule indices once.
    ///
    /// @param circuitLayout Layout read synchronously without copying or retaining it.
    /// @param faultConfiguration Ignored by this direct QuEST backend.
    /// @param noise Noise model supplying the localized channels.
    ////////////////////////////////////////////////////////////
    void Evolve(
        const CircuitLayout& circuitLayout,
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies Hadamard to simulator qubit indices.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    void H(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies S to simulator qubit indices.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    void S(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies CNOT to simulator control-target pairs.
    ///
    /// @param controlTargets Flattened backend control-target qubit pairs.
    ////////////////////////////////////////////////////////////
    void CNOT(const std::vector<std::uint64_t>& controlTargets) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies controlled-Z to simulator control-target pairs.
    ///
    /// @param controlTargets Flattened backend control-target qubit pairs.
    ////////////////////////////////////////////////////////////
    void CZ(const std::vector<std::uint64_t>& controlTargets) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies controlled-Y to simulator control-target pairs.
    ///
    /// @param controlTargets Flattened backend control-target qubit pairs.
    ////////////////////////////////////////////////////////////
    void CY(const std::vector<std::uint64_t>& controlTargets) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies SWAP to simulator qubit pairs.
    ///
    /// @param qubits Flattened backend qubit pairs to swap.
    ////////////////////////////////////////////////////////////
    void SWAP(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-Z to simulator qubit indices.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    void Z(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-X to simulator qubit indices.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    void X(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Applies Pauli-Y to simulator qubit indices.
    ///
    /// @param qubits Backend qubit IDs to operate on.
    ////////////////////////////////////////////////////////////
    void Y(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Resets simulator qubit indices to the +Z eigenstate.
    ///
    /// Uses a deterministic damping channel in ordinary execution. Conditioned
    /// execution delegates to the base measurement-and-correction reset so branch
    /// decisions are tracked.
    ///
    /// @param qubits Backend qubit IDs to reset.
    ////////////////////////////////////////////////////////////
    void RZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Measures simulator qubit indices in the Z basis.
    ///
    /// @param qubits Backend qubit IDs to measure.
    /// @return Signed outcomes in qubit order: +/-1 for deterministic measurements,
    ///         +/-2 when both branches exceed MEASUREMENT_BRANCH_TOLERANCE. Ordinary
    ///         outcomes use Born probabilities; active controls may select a branch.
    ////////////////////////////////////////////////////////////
    std::vector<std::int8_t> MZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Non-demolition Pauli eigenvalue probe from @f$\mathrm{Tr}(\rho P)@f$.
    ///
    /// Builds @f$P@f$ on the register and evaluates @f$\mathrm{Tr}(\rho P)@f$.
    ///
    /// @param pauli Pauli support; its stored sign is ignored. Unknown coordinates
    ///        may be registered by GetQubitID even though this method is const.
    /// @return Real Pauli expectation in @f$[-1, 1]@f$.
    ////////////////////////////////////////////////////////////
    double PeekPauliExpectation(const PauliOperator& pauli) const override;

    ////////////////////////////////////////////////////////////
    /// @brief Bring into scope the AddQubits method from the base class.
    ///
    /// @param qubits Logical coordinates that should be available in the backend.
    ////////////////////////////////////////////////////////////
    using SimulatorBase::AddQubits;

    ////////////////////////////////////////////////////////////
    /// @brief Appends zero-initialized qubits to the density register.
    ///
    /// Allocates a larger density matrix and copies the existing @f$\rho@f$ block with new
    /// qubits in @f$|0\rangle@f$.
    ///
    /// @param additionalQubits Number of qubits to append.
    ////////////////////////////////////////////////////////////
    void AddQubits(std::uint64_t additionalQubits) override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Embeds the current density matrix in a larger register with new qubits in @f$|0\rangle@f$.
    ///
    /// Copies the leading @f$2^n\times 2^n@f$ block (unchanged row/column indices) into the enlarged
    /// register. Destroys @p qureg and replaces it with a density register of @p newNumQubits qubits.
    ///
    /// @param qureg Density register to enlarge (updated in place).
    /// @param newNumQubits Target qubit count (must exceed the current count).
    ////////////////////////////////////////////////////////////
    static void EmbedDensityMatrixIntoLargerQureg(Qureg& qureg, std::uint64_t newNumQubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies localized CPTP channels from @p noise for selected localization indices.
    ///
    /// The first physical target names the leftmost matrix tensor factor; targets are
    /// reversed only at the QuEST channel boundary. Native gate control/target order is unchanged.
    ///
    /// @param noise Active noise model.
    /// @param channelInfidelity Historical parameter name; value is the configured physical noise parameter before
    ///        per-location weighting.
    /// @param localizedIndices Localization schedule indices to apply.
    ////////////////////////////////////////////////////////////
    void ApplyLocalizedChannels(
        const Noise& noise,
        double channelInfidelity,
        const std::vector<std::size_t>& localizedIndices);

    ////////////////////////////////////////////////////////////
    /// @brief Per-instance random engine used to sample measurements.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng;

    ////////////////////////////////////////////////////////////
    /// @brief QuEST density-matrix register holding @f$\rho@f$.
    ////////////////////////////////////////////////////////////
    Qureg qureg{};
};

#endif  // DENSITY_MATRIX_HPP
