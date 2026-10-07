////////////////////////////////////////////////////////////
/// @file Simulator.hpp
/// @brief Runtime facade over registered quantum-simulation backends.
///
/// Selects the configured backend and forwards state, gate, measurement and
/// noise operations through SimulatorBase. Copying the facade clones its backend
/// state rather than sharing a mutable quantum register.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef SIMULATOR_HPP
#define SIMULATOR_HPP

#include <Simulation/Simulator/SimulatorBase.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>

////////////////////////////////////////////////////////////
/// @class Simulator
/// @brief Selects and owns one @c SimulatorBase backend via @c std::unique_ptr.
///
/// Use @c operator() to access the active backend without facade passthrough methods.
/// Copy and copy-assignment deep-clone the backend through @c SimulatorBase::Clone().
/// Default construction and move-from leave the facade without a backend until copy-assigned
/// or constructed with an identifier; @c operator() throws in that state.
////////////////////////////////////////////////////////////
class Simulator {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an empty facade (no backend; use copy-assignment to populate).
    ////////////////////////////////////////////////////////////
    Simulator() noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a simulator backend from a configuration identifier.
    ///
    /// @param simulatorIdentifier Exact registered simulator-backend identifier.
    /// @param numQubits Number of qubits for the register.
    /// @param rng Random engine forwarded to the constructed backend.
    /// @throws std::invalid_argument If @p simulatorIdentifier is not recognized.
    ////////////////////////////////////////////////////////////
    Simulator(
        const std::string& simulatorIdentifier,
        uint64_t numQubits,
        std::mt19937 rng = std::mt19937(std::random_device{}()));

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor (clones the active backend).
    ///
    /// @param other Simulator whose backend is cloned.
    ////////////////////////////////////////////////////////////
    Simulator(const Simulator& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy-assigns by cloning the other simulator's backend.
    ///
    /// @param other Simulator to copy from.
    /// @return Reference to this simulator.
    ////////////////////////////////////////////////////////////
    Simulator& operator=(const Simulator& other);

    ////////////////////////////////////////////////////////////
    /// @brief Move constructor (transfers backend ownership and identifier).
    ///
    /// @param other Simulator wrapper whose backend ownership is transferred.
    ////////////////////////////////////////////////////////////
    Simulator(Simulator&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Move-assigns backend ownership and identifier from another simulator.
    ///
    /// @param other Simulator whose backend ownership is transferred.
    /// @return Reference to this simulator.
    ////////////////////////////////////////////////////////////
    Simulator& operator=(Simulator&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Replaces the active backend's stochastic-evolution random stream.
    ///
    /// StateVector and FrameFactoredStateVector use this stream for both measurements
    /// and Kraus trajectories; StabilizerState uses it for measurements.
    ///
    /// @param seed Optional explicit seed; omit it to use fresh entropy.
    /// @throws std::logic_error If no backend is owned.
    ////////////////////////////////////////////////////////////
    void ReseedMeasurementRNG(std::optional<std::uint64_t> seed = std::nullopt);

    ////////////////////////////////////////////////////////////
    /// @brief Returns whether a backend is owned (false after default construction or move-from).
    ///
    /// @return True if this wrapper currently owns a backend.
    ////////////////////////////////////////////////////////////
    bool HasBackend() const noexcept;

    ////////////////////////////////////////////////////////////
    /// @brief Returns a mutable reference to the active backend.
    ///
    /// @return Mutable reference to the active simulator backend.
    /// @throws std::logic_error If no backend is owned.
    ////////////////////////////////////////////////////////////
    SimulatorBase& operator()();

    ////////////////////////////////////////////////////////////
    /// @brief Returns a const reference to the active backend.
    ///
    /// @return Const reference to the active simulator backend.
    /// @throws std::logic_error If no backend is owned.
    ////////////////////////////////////////////////////////////
    const SimulatorBase& operator()() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns the backend identifier string.
    ///
    /// @return Stored identifier; empty on default construction. No backend check is performed.
    ////////////////////////////////////////////////////////////
    const std::string& GetSimulatorIdentifier() const;

    ////////////////////////////////////////////////////////////
    /// @brief Returns a simulator identifier, optionally sanitized for filesystem paths.
    ///
    /// @param simulatorIdentifier Identifier text; no alias normalization or registration check is performed.
    /// @param filesystemSafe If true, replace characters unsafe for directory names.
    /// @return Input string or its filesystem-sanitized form.
    ////////////////////////////////////////////////////////////
    static std::string ConstructSimulatorIdentifier(
        const std::string& simulatorIdentifier,
        bool filesystemSafe = false);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Throws if @c backend is null.
    ////////////////////////////////////////////////////////////
    void EnsureHasBackend() const;

    ////////////////////////////////////////////////////////////
    /// @brief Configuration identifier selecting the active backend type.
    ////////////////////////////////////////////////////////////
    std::string simulatorIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Active quantum simulator backend.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<SimulatorBase> backend;
};

#endif  // SIMULATOR_HPP
