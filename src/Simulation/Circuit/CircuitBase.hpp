////////////////////////////////////////////////////////////
/// @file CircuitBase.hpp
/// @brief Foundational class for arbitrary quantum circuit simulation with integrated components.
///
/// This file contains the definition of the CircuitBase class, which serves as the foundational
/// abstract base class for arbitrary quantum circuit simulation in FaultSim. The class integrates
/// encoding, noise, and decoding components into a unified execution pipeline, providing the
/// core infrastructure for simulating quantum circuits with error correction and mitigation capabilities.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUIT_BASE_HPP
#define CIRCUIT_BASE_HPP

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Progress/ProgressBar.hpp>
#include <Simulation/Simulator/Simulator.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <ranges>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

////////////////////////////////////////////////////////////
/// @class CircuitBase
/// @brief Base execution interface for logical circuits with encoding, noise, and decoding.
///
/// Owns the components used to initialize and run each logical circuit configuration.
////////////////////////////////////////////////////////////
class CircuitBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a CircuitBase object with specific components.
    ///
    /// This constructor initializes the Noise, Encoding, and Decoding components
    /// using the provided string parameters for the noise scheme, encoding scheme,
    /// and a list of decoder names.
    ///
    /// @param circuitConfig The configuration of the circuit being constructed.
    /// @param noiseScheme The noise to be applied in the simulation.
    /// @param noiseRange A tuple containing the min, max, and resolution of the configured physical noise parameter.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param encodingScheme The encoding scheme for the logical qubits.
    /// @param decoderNames The list of decoderNames to be used in the simulation.
    /// @param quickSimulation Whether to use decoding/encoding shortcuts that preserve the expected results.
    /// @param noisePlacement Placement used for ordinary noisy operations.
    /// @param decompositionApproximationTolerance Relative Pauli transfer matrix (PTM) allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    ////////////////////////////////////////////////////////////
    CircuitBase(
        const std::string& circuitConfig,
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric,
        const std::string& encodingScheme,
        const std::vector<std::string>& decoderNames,
        const bool quickSimulation,
        NoisePlacement noisePlacement = NoisePlacement::AFTER,
        double decompositionApproximationTolerance = 0.0);

    ////////////////////////////////////////////////////////////
    /// @brief Virtual destructor for CircuitBase.
    ///
    /// Ensures derived class destructors are invoked as expected
    /// when deleting via a base class pointer.
    ////////////////////////////////////////////////////////////
    virtual ~CircuitBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Sets up the circuit with the given configuration.
    ///
    /// Calls `encoding().Initialize` with the supplied layouts and logical-noise flags, then initializes
    /// localization, drops the configured channel-infidelity points from the first unreachable one upward, and
    /// initializes decoding (when supported). Circuit rendering is a separate post-processing operation.
    ///
    /// @param circuitLayouts Per-component logical layouts keyed by component identifiers.
    /// @param initalStateObservableConfigs Map from initialization labels to `(observable, component id)` rows; must be
    ///                                     non-empty (see `EncodingBase::Initialize`).
    /// @param noisyLogicalInitialization Whether logical initialization is treated as noisy for encoding.
    /// @param noisyLogicalObservables Whether logical terminal measurement is treated as noisy for encoding.
    /// @param simulatorIdentifier Registered quantum-simulator backend identifier used for encoding setup.
    /// @param declaredLogicalQubitCount Optional positive flat-register width forwarded to encoding
    ///        initialization. Includes untouched qubits without padding the supplied logical layouts.
    ///        Omission retains support-based inference; see EncodingBase::Initialize for coordinate rules.
    /// @throws std::runtime_error If the range has several points and none of them is reachable.
    ////////////////////////////////////////////////////////////
    void Setup(
        const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
        const CircuitConfigurationMap& initalStateObservableConfigs,
        bool noisyLogicalInitialization,
        bool noisyLogicalObservables,
        const std::string& simulatorIdentifier,
        std::optional<std::uint64_t> declaredLogicalQubitCount = std::nullopt);

    ////////////////////////////////////////////////////////////
    /// @brief Runs the circuit simulation with a given noise parameter.
    ///
    /// Executes one encoding run under the active noise parameter. A rejection-capable encoding
    /// may sample several fault configurations before producing accepted trial data; the result
    /// retains both the accepted data and every rejected configuration.
    ///
    /// @param simulatorIdentifier Registered quantum-simulator backend used for trial evolution.
    /// @return Accepted trial data and rejected sampled configurations, each keyed by result
    ///         identifier and circuit configuration as documented by `EncodingRunResult`.
    ////////////////////////////////////////////////////////////
    EncodingRunResult Run(const std::string& simulatorIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Gets the identifier of the circuit layout.
    ///
    /// @param filesystemSafe Whether to return the filesystem identity, including file-content identity when
    ///        applicable.
    /// @return The name/identifier of the circuit layout.
    ////////////////////////////////////////////////////////////
    std::string GetCircuitIdentifier(bool filesystemSafe = false) const;

    ////////////////////////////////////////////////////////////
    /// @brief Gets the quick simulation flag.
    ///
    /// @return True if quick simulation mode is enabled; false otherwise.
    ////////////////////////////////////////////////////////////
    bool CheckQuickSimulation() const;

    ////////////////////////////////////////////////////////////
    /// @brief Noise-free logical success per circuit configuration row.
    ///
    /// Set from @c CalculateIdealCircuitObservableExpectation after encoding
    /// initialization. Keys are component identifiers from observable configs.
    ///
    /// @return Cached values in @f$[0,1]@f$ keyed by circuit configuration id.
    ////////////////////////////////////////////////////////////
    const std::unordered_map<std::string, double>& GetIdealCircuitObservableExpectation() const;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a clone of the CircuitBase object.
    ///
    /// This pure virtual method must be implemented by derived classes
    /// to create a copy of the object. It returns a unique pointer to a
    /// new instance of the derived class.
    ///
    /// @return A unique pointer to a copy of the CircuitBase object.
    ////////////////////////////////////////////////////////////
    virtual std::unique_ptr<CircuitBase> Clone() const = 0;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Noise-free success per circuit configuration row.
    ///
    /// Empty observables are @c 1.0; otherwise noise-free @c StabilizerState evolution and
    /// @c PeekPauliExpectation, mapped to Pauli-projector success @f$(1 + s\langle P\rangle)/2@f$.
    /// A repeated configuration id is overwritten by the last visited row; rows
    /// are not averaged. Initialization groups are visited in unordered-map order.
    ///
    /// @return Ideal observable success values keyed by circuit configuration id.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<std::string, double> CalculateIdealCircuitObservableExpectation() const;

    ////////////////////////////////////////////////////////////
    /// @brief The circuit layout identifier string.
    ////////////////////////////////////////////////////////////
    std::string circuitIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Filesystem identity frozen when the circuit is constructed.
    ///
    /// File-backed circuits append a fingerprint of the parsed input layout.
    /// Later edits to the input file cannot redirect an already constructed run.
    ////////////////////////////////////////////////////////////
    std::string filesystemCircuitIdentifier;

    ////////////////////////////////////////////////////////////
    /// @brief Flag indicating whether quick simulation heuristics are enabled.
    ////////////////////////////////////////////////////////////
    bool quickSimulation;

    ////////////////////////////////////////////////////////////
    /// @brief Cached @c GetIdealCircuitObservableExpectation (written in @c Setup).
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, double> idealCircuitObservableExpectation;

  public:
    ////////////////////////////////////////////////////////////
    /// @brief Integrated noise component used by the circuit.
    ////////////////////////////////////////////////////////////
    Noise noise;

    ////////////////////////////////////////////////////////////
    /// @brief Encoding component applied to the circuit.
    ////////////////////////////////////////////////////////////
    Encoding encoding;

    ////////////////////////////////////////////////////////////
    /// @brief Decoding component managing decoder backends.
    ////////////////////////////////////////////////////////////
    Decoding decoding;
};

#endif  // CIRCUIT_BASE_HPP
