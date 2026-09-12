////////////////////////////////////////////////////////////
/// @file StateVector.hpp
/// @brief Pure statevector quantum simulator backed by QuEST.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef STATE_VECTOR_HPP
#define STATE_VECTOR_HPP

#include <Simulation/Simulator/SimulatorBase.hpp>
#include <quest.h>
#include <Simulation/Utility/Utility.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

class Noise;

////////////////////////////////////////////////////////////
/// @class StateVector
/// @brief @f$n@f$-qubit pure-state simulator using QuEST statevectors.
///
/// Mirrors the circuit-evolution workflow of @c StabilizerState for Clifford gates and
/// measurements. Construction calls @c initQuESTEnv when needed; the QuEST register is destroyed in
/// the destructor but the global environment is not finalized.
///
/// Direct @c Evolve with @c Noise applies only unitary Kraus factors; non-unitary channels
/// throw @c std::runtime_error. Fault-template sampling is stabilizer-only; this backend uses
/// localized channel noise from @c Noise.
////////////////////////////////////////////////////////////
class StateVector : public SimulatorBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an @f$n@f$-qubit zero statevector.
    ///
    /// @param numQubits Number of qubits in the QuEST register.
    /// @param rng Random engine used for measurement sampling.
    ////////////////////////////////////////////////////////////
    StateVector(
        uint64_t numQubits = 1,
        std::mt19937 rng = std::mt19937(std::random_device{}()));

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor (independent QuEST register with copied RNG state).
    ///
    /// Call @c ReseedMeasurementRNG when the copy represents a statistically independent trial.
    ///
    /// @param other State to copy.
    ////////////////////////////////////////////////////////////
    StateVector(const StateVector& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment (clones the QuEST register; does not alias @p other).
    ///
    /// @param other State to copy from.
    /// @return Reference to this object.
    ////////////////////////////////////////////////////////////
    StateVector& operator=(const StateVector& other);

    ////////////////////////////////////////////////////////////
    /// @brief Destructor; destroys the QuEST register.
    ////////////////////////////////////////////////////////////
    ~StateVector();

    ////////////////////////////////////////////////////////////
    /// @brief Returns an owning copy of this statevector backend.
    ///
    /// @return New statevector backend with copied state and bookkeeping.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<SimulatorBase> Clone() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Reseeds this statevector's measurement-randomness stream.
    ///
    /// @param seed Optional explicit seed; omit it to use fresh entropy.
    ////////////////////////////////////////////////////////////
    void ReseedMeasurementRNG(
        std::optional<std::uint64_t> seed = std::nullopt) override;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of qubits in the QuEST register.
    ///
    /// @return @c qureg.numQubits after construction.
    ////////////////////////////////////////////////////////////
    uint64_t GetNumQubits() const override;

    ////////////////////////////////////////////////////////////
    /// @brief Expose base-class Evolve overloads alongside the noisy execution overrides.
    /// @see SimulatorBase::Evolve for each overload's input and execution contract.
    ////////////////////////////////////////////////////////////
    using SimulatorBase::Evolve;

    ////////////////////////////////////////////////////////////
    /// @brief Executes prepared cycles with direct localized unitary noise channels.
    ///
    /// @param circuit Prepared instructions with a compatible backend and mapping.
    /// @param faultConfiguration Ignored by this direct QuEST backend.
    /// @param noise Localized unitary channels applied at scheduled pre/post-cycle positions.
    ////////////////////////////////////////////////////////////
    void Evolve(const PreparedCircuit& circuit, const SampledFaultConfiguration& faultConfiguration, const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves under instruction cycles and applies localized channel noise.
    ///
    /// @param instructionCycleCircuits Circuit layouts to execute.
    /// @param faultConfiguration Ignored by this direct QuEST backend.
    /// @param noise Noise model supplying localization and channels.
    ////////////////////////////////////////////////////////////
    void Evolve(
        const std::vector<CircuitLayout>& instructionCycleCircuits,
        const SampledFaultConfiguration& faultConfiguration,
        const Noise& noise) override;

    ////////////////////////////////////////////////////////////
    /// @brief Evolves one layout with localized unitary channels before and after each cycle.
    ///
    /// Each cycle advances both the execution and noise-schedule indices once.
    ///
    /// @param circuitLayout Layout read synchronously without copying or retaining it.
    /// @param faultConfiguration Ignored by this direct QuEST backend.
    /// @param noise Noise model supplying the localized unitary channels.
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
    /// @brief Measures simulator qubit indices in the Z basis.
    ///
    /// @param qubits Backend qubit IDs to measure.
    /// @return Signed outcomes in qubit order: +/-1 for deterministic measurements,
    ///         +/-2 when both branches exceed MEASUREMENT_BRANCH_TOLERANCE. Ordinary
    ///         outcomes use Born probabilities; active controls may select a branch.
    ////////////////////////////////////////////////////////////
    std::vector<std::int8_t> MZ(const std::vector<std::uint64_t>& qubits) override;

    ////////////////////////////////////////////////////////////
    /// @brief Non-demolition Pauli eigenvalue probe from @f$\langle\psi|P|\psi\rangle@f$.
    ///
    /// Builds @f$P@f$ on the register and evaluates the real expectation.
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
    /// @brief Grows the QuEST statevector register.
    ///
    /// @param additionalQubits Number of backend qubits to append.
    ////////////////////////////////////////////////////////////
    void AddQubits(std::uint64_t additionalQubits) override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Embeds the current statevector in a larger register with new qubits in @f$|0\rangle@f$.
    ///
    /// Copies amplitudes at unchanged little-endian indices (new qubit bits zero). Destroys @p qureg
    /// and replaces it with a register of @p newNumQubits qubits.
    ///
    /// @param qureg Register to enlarge (updated in place).
    /// @param newNumQubits Target qubit count (must exceed the current count).
    ////////////////////////////////////////////////////////////
    static void EmbedStateVectorIntoLargerQureg(Qureg& qureg, std::uint64_t newNumQubits);

    ////////////////////////////////////////////////////////////
    /// @brief Applies localized unitary Kraus maps from @p noise for selected localization indices.
    ///
    /// @param noise Active noise model.
    /// @param channelInfidelity Historical parameter name; value is the configured physical noise parameter before per-location weighting.
    /// @param localizedIndices Localization schedule indices to apply.
    /// @throws std::runtime_error If @p noise contains non-unitary effects.
    ////////////////////////////////////////////////////////////
    void ApplyLocalizedUnitaryChannels(
        const Noise& noise,
        double channelInfidelity,
        const std::vector<std::size_t>& localizedIndices);

    ////////////////////////////////////////////////////////////
    /// @brief Per-instance random engine used to sample measurements.
    ////////////////////////////////////////////////////////////
    std::mt19937 rng;

    ////////////////////////////////////////////////////////////
    /// @brief QuEST pure-state register holding @f$|\psi\rangle@f$.
    ////////////////////////////////////////////////////////////
    Qureg qureg{};

    ////////////////////////////////////////////////////////////
    /// @brief Allocated register width, updated when qubits are appended; not coordinate-map size.
    ////////////////////////////////////////////////////////////
    uint64_t allocatedQubits = 0;
};

#endif // STATE_VECTOR_HPP
