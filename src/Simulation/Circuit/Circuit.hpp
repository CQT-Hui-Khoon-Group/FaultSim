////////////////////////////////////////////////////////////
/// @file Circuit.hpp
/// @brief Dynamic interface for arbitrary quantum circuit simulation and management.
///
/// This file defines the runtime circuit facade. It normalizes circuit identifiers,
/// constructs registered `CircuitBase` implementations, and delegates circuit-specific
/// expansion, metadata, compatibility, aggregation, and execution behavior.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CIRCUIT_HPP
#define CIRCUIT_HPP

#include <array>
#include <filesystem>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "CircuitFile.hpp"
#include "Memory.hpp"
#include "Random.hpp"
////////////////////////////////////////////////////////////
///******************************************///
/// ^^^Include additional circuit files here ///
///******************************************///
////////////////////////////////////////////////////////////

class Noise;

////////////////////////////////////////////////////////////
/// @brief Circuit submodule names accepted by dynamic circuit construction.
////////////////////////////////////////////////////////////
inline const std::array<std::string, 3> CIRCUIT_SUBMODULES = {
    "Memory",
    "Random",
    "CircuitFile",
};

////////////////////////////////////////////////////////////
/// @class Circuit
/// @brief High-level interface for simulating parameterized quantum circuits.
///
/// The Circuit class serves as a dynamic front-end to the FaultSim simulation framework,
/// enabling users to configure a registered quantum circuit from an identifier, apply noise,
/// run decoding routines, and manage simulation metadata.
///
/// This class wraps a unique pointer to an abstract `CircuitBase` implementation and
/// dispatches simulation logic through that polymorphic interface.
////////////////////////////////////////////////////////////
class Circuit {
  public:
    ////////////////////////////////////////////////////////////////
    /// @brief Constructs a Circuit object based on a descriptor string.
    ///
    /// This constructor parses @p circuitConfig to select a registered circuit implementation.
    /// The identifier may contain implementation-specific arguments.
    ///
    /// @param circuitConfig Registered circuit identifier and optional arguments.
    /// @param noiseScheme Configured noise specification.
    /// @param noiseRange A tuple specifying the min, max, and resolution of the configured physical noise parameter.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param encodingScheme Registered encoding identifier.
    /// @param decoderNames A list of decoder backends to use.
    /// @param simulatorIdentifier Registered quantum-simulator backend identifier.
    /// @param quickSimulation Enables optimization heuristics if true.
    /// @param noisePlacement Placement used for ordinary noisy operations.
    /// @param decompositionApproximationTolerance Relative PTM allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    /// @throws std::invalid_argument If the specified circuit type is not implemented or not integrated.
    ////////////////////////////////////////////////////////////////
    Circuit(
        const std::string& circuitConfig,
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric,
        const std::string& encodingScheme,
        const std::vector<std::string>& decoderNames,
        const std::string& simulatorIdentifier = "StabilizerState",
        const bool quickSimulation = false,
        NoisePlacement noisePlacement = NoisePlacement::after,
        double decompositionApproximationTolerance = 0.0);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Constructs a unique identifier string for a given circuit layout.
    ///
    /// Converts a circuit layout name or configuration into a standardized identifier string used for
    /// file naming, directory structure, and plotting. Registered types normalize
    /// their arguments; unknown type names pass through without construction validation.
    ///
    /// @param circuitConfig Name of the circuit configuration.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return Unique circuit layout identifier string.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string ConstructCircuitIdentifier(
        const std::string& circuitConfig,
        bool filesystemSafe = false);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Returns the list of component circuits in a composite configuration.
    ///
    /// Parses the given circuit configuration string and determines whether
    /// it represents a single circuit or a composite of multiple circuits.
    ///
    /// @param compositeConfig The name of the (possibly composite) circuit configuration.
    /// @return A vector of circuit configuration strings representing component circuits.
    /// @throws std::invalid_argument If the circuit type is unknown for composite handling.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentCircuitConfigurations(
        const std::string& compositeConfig);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Returns the logical qubit count and nonidentity gate count for one concrete circuit.
    ///
    /// Dispatches circuit-specific loading and interpretation to the registered circuit type. The
    /// returned pair is used when resolving circuit-dependent encoding components before simulation.
    ///
    /// @param circuitConfig Full concrete circuit configuration.
    /// @return Pair whose first value is logical qubit count and second value is nonidentity gate count.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::pair<std::size_t, std::size_t> GetLogicalQubitAndGateCount(
        const std::string& circuitConfig);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief True if logical state-preparation and/or measurement (SPAM) is localized as noisy for this component.
    ///
    /// Delegates the logical preparation/measurement-site test to the registered circuit type.
    ///
    /// @param componentCircuitConfig Full component circuit identifier.
    /// @param noise Noise model providing localization.
    /// @return True if the component's logical preparation or measurement sites are noisy.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static bool HasSPAMErrors(
        const std::string& componentCircuitConfig,
        Noise& noise);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Per-type merge hint for keeping a multi-component configuration as one simulation string.
    ///
    /// Delegates to the registered circuit type after applying the same identifier normalization used
    /// during composite expansion.
    ///
    /// @param circuitConfig Full circuit configuration string (same form as `ResolveCompositeCircuitConfigurations`).
    /// @param noise Noise model (passed through for a uniform signature; not all implementations use it).
    /// @return Whether `ResolveCompositeCircuitConfigurations` may keep the composite intact after SPAM checks pass.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static bool ComponentsShareCircuitBody(
        const std::string& circuitConfig,
        Noise& noise);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Resolves whether a composite circuit should be simulated as a whole or by components.
    ///
    /// Expands a composite configuration into its component circuit identifiers. If any component has
    /// logical SPAM noise per `HasSPAMErrors`, returns the list of component configs. Otherwise, if
    /// `ComponentsShareCircuitBody` is false for this composite type, returns that same list (split).
    /// Otherwise returns a one-element vector containing the original `circuitConfig` so one encoding run
    /// can treat the composite as a unit.
    /// @param circuitConfig The user-requested circuit configuration.
    /// @param noise Configured noise model (same instance as used for compatibility checks in `Main`).
    /// @note Merge-vs-split after SPAM is decided only by `Circuit::ComponentsShareCircuitBody` dispatching to the
    ///       concrete circuit type (see per-type `ComponentsShareCircuitBody` implementations).
    /// @return A vector of circuit configurations to simulate explicitly.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::string> ResolveCompositeCircuitConfigurations(
        const std::string& circuitConfig,
        Noise& noise);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Aggregates result matrices from the components of a circuit configuration.
    ///
    /// Delegates raw or fitted component results and uncertainty-column indices to
    /// the circuit type's aggregation implementation. Its weighting and uncertainty
    /// rules apply; this facade does not average values or CI endpoints itself.
    ///
    /// @param circuitConfig The name of the composite circuit configuration.
    /// @param componentResults A map from circuit components to the collated results.
    /// @param uncertaintyColumns Tuple of {variance column, lower-CI column, upper-CI column};
    ///        use -1 for absent columns. Column 0 is x and column 1 is mean when uncertainty is present.
    /// @param confidenceLevel Confidence level used for CI/variance conversion.
    /// @return A matrix (vector of vectors) representing the aggregated data.
    /// @throws std::invalid_argument If the circuit type is unknown for aggregation.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::vector<double>> AggregateData(
        const std::string& circuitConfig,
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentResults,
        std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
        double confidenceLevel = 95.0);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Extracts and formats sweep-factor information for circuit layouts.
    ///
    /// Given a set of circuit layouts and a sweep-factor attribute (e.g., "QubitCount"),
    /// this function constructs a formatted attribute label and a nested map describing
    /// the relationship between circuit types and their relevant subtypes/components.
    /// Used for organizing data and labeling plots in multi-factor visualizations.
    ///
    /// @param circuitConfigs List of circuit layout identifiers (e.g., names or configs).
    /// @param circuitAttribute Attribute to be swept (e.g., "QubitCount").
    /// @return Pair of (formatted attribute name, group key -> concrete circuit id -> attribute value).
    /// @throws std::invalid_argument If a component type has no sweep-attribute dispatch.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::pair<std::string, std::unordered_map<std::string, std::unordered_map<std::string, double>>> GetRelevantCircuitInfo(
        const std::vector<std::string>& circuitConfigs,
        const std::string& circuitAttribute);

    ////////////////////////////////////////////////////////////
    /// @brief Copy Constructor.
    ///
    /// Initializes this Circuit from another Circuit instance, cloning any underlying implementation.
    ///
    /// @param other The Circuit object to be copied.
    ////////////////////////////////////////////////////////////
    Circuit(const Circuit& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment operator.
    ///
    /// Copies another Circuit into this one, cloning any underlying implementation.
    ///
    /// @param other The Circuit object to be copied.
    /// @return Reference to this Circuit object.
    ////////////////////////////////////////////////////////////
    Circuit& operator=(const Circuit& other);

    ////////////////////////////////////////////////////////////
    /// @brief Move constructor (noexcept).
    ///
    /// Moves circuit implementation ownership into this wrapper.
    ///
    /// @param other Circuit wrapper whose implementation ownership is transferred.
    ////////////////////////////////////////////////////////////
    Circuit(Circuit&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Move assignment operator (noexcept).
    ///
    /// Moves circuit implementation ownership into this wrapper.
    ///
    /// @return Reference to this Circuit object.
    ////////////////////////////////////////////////////////////
    Circuit& operator=(Circuit&&) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Provides access to the underlying CircuitBase instance.
    ///
    /// @return Reference to the underlying CircuitBase.
    /// @throws std::runtime_error If the Circuit has not been initialized.
    ////////////////////////////////////////////////////////////
    CircuitBase& operator()();

    ////////////////////////////////////////////////////////////
    /// @brief Provides read-only access to the underlying CircuitBase instance.
    ///
    /// @return Const reference to the underlying CircuitBase.
    /// @throws std::runtime_error If the Circuit has not been initialized.
    ////////////////////////////////////////////////////////////
    const CircuitBase& operator()() const;
    
  private:
    ///////////////////////////////////////////
    /// Unique pointer to the CircuitBase object.
    ///////////////////////////////////////////
    std::unique_ptr<CircuitBase> circuitBase;
};

#endif  // CIRCUIT_HPP
