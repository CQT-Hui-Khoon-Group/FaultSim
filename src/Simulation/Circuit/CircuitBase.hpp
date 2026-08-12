////////////////////////////////////////////////////////////
/// @file CircuitBase.hpp
/// @brief Foundational class for arbitrary quantum circuit simulation with integrated components.
///
/// This file contains the definition of the CircuitBase class, which serves as the foundational
/// abstract base class for arbitrary quantum circuit simulation in FaultSim. The class integrates
/// encoding, noise, and decoding components into a unified execution pipeline, providing the
/// core infrastructure for simulating quantum circuits with error correction and mitigation capabilities.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUITBASE_HPP
#define CIRCUITBASE_HPP

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Encoding/Encoding.hpp>
#include <Simulation/Simulator/Simulator.hpp>
#include <Simulation/Noise/Noise.hpp>
#include <Simulation/Progress/ProgressBar.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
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
/// @brief Represents a base class for quantum error correction circuits.
///
/// The CircuitBase class now integrates encoding, noise, and decoding
/// into its execution as member objects.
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
    /// @param simulatorIdentifier Backend id forwarded to encoding construction/setup only (@c StabilizerState, @c StateVector, @c DensityMatrix).
    /// @param quickSimulation Whether to use decoding/encoding shortcuts that preserve the expected results.
    /// @param noisePlacement Placement used for ordinary noisy operations.
    /// @param decompositionApproximationTolerance Relative PTM allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    ////////////////////////////////////////////////////////////
    CircuitBase(
        const std::string& circuitConfig,
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric,
        const std::string& encodingScheme,
        const std::vector<std::string>& decoderNames,
        const std::string& simulatorIdentifier,
        const bool quickSimulation,
        NoisePlacement noisePlacement = NoisePlacement::after,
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
    /// localization and decoding (when supported), and may export a conceptual circuit diagram when verbose.
    ///
    /// @param circuitLayouts Per-component logical layouts keyed by component identifiers.
    /// @param initalStateObservableConfigs Map from initialization labels to `(observable, component id)` rows; must be
    ///                                     non-empty (see `EncodingBase::Initialize`).
    /// @param noisyLogicalInitialization Whether logical initialization is treated as noisy for encoding.
    /// @param noisyLogicalObservables Whether logical terminal measurement is treated as noisy for encoding.
    /// @param simulatorIdentifier Quantum simulator backend for encoding setup (@c StabilizerState, @c StateVector, @c DensityMatrix).
    ////////////////////////////////////////////////////////////
    void Setup(
        const std::unordered_map<std::string, CircuitLayout>& circuitLayouts,
        const std::unordered_map<PauliEigenstate, std::vector<std::pair<PauliOperator, std::string>>>& initalStateObservableConfigs,
        bool noisyLogicalInitialization,
        bool noisyLogicalObservables,
        const std::string& simulatorIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Runs the circuit simulation with a given noise parameter.
    ///
    /// Executes a single trial under the current localization's noise parameter and returns
    /// a nested map of results by decoder and circuit configuration.
    ///
    /// @param simulatorIdentifier Quantum simulator backend for trial evolution (@c StabilizerState, @c StateVector, @c DensityMatrix).
    /// @return A map where the key is the decoder name and the value is a map from circuit
    ///         configuration identifier to its TrialData for this trial.
    ////////////////////////////////////////////////////////////
    std::unordered_map<std::string, std::unordered_map<std::string, TrialData>> Run(
        const std::string& simulatorIdentifier);

    ////////////////////////////////////////////////////////////////
    /// @brief Gets the identifier of the circuit layout.
    ///
    /// @param filesystemSafe Whether to escape characters that are unsafe in filenames.
    /// @return The name/identifier of the circuit layout.
    ////////////////////////////////////////////////////////////////
    std::string GetCircuitIdentifier(bool filesystemSafe = false) const;

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Gets the quick simulation flag.
    ///
    /// @return True if quick simulation mode is enabled; false otherwise.
    //////////////////////////////////////////////////////////////////////////////////////////////////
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
    /// Multiple rows sharing a configuration id are averaged for that key only.
    ///
    /// @return Ideal observable success values keyed by circuit configuration id.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<std::string, double> CalculateIdealCircuitObservableExpectation() const;

    ///////////////////////////////////////////
    /// The circuit layout identifier string.
    ///////////////////////////////////////////
    std::string circuitIdentifier;

    ///////////////////////////////////////////
    /// Flag indicating whether quick simulation heuristics are enabled.
    ///////////////////////////////////////////
    bool quickSimulation;

    ///////////////////////////////////////////
    /// Cached @c GetIdealCircuitObservableExpectation (written in @c Setup).
    ///////////////////////////////////////////
    std::unordered_map<std::string, double> idealCircuitObservableExpectation;
  public:
    ///////////////////////////////////////////
    /// Integrated noise component used by the circuit.
    ///////////////////////////////////////////
    Noise noise;

    ///////////////////////////////////////////
    /// Encoding component applied to the circuit.
    ///////////////////////////////////////////
    Encoding encoding;

    ///////////////////////////////////////////
    /// Decoding component managing decoder backends.
    ///////////////////////////////////////////
    Decoding decoding;
};

#endif  // CIRCUITBASE_HPP
