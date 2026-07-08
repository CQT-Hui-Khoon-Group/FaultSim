////////////////////////////////////////////////////////////
/// @file Localization.hpp
/// @brief Dynamic interface for noise localization strategies and spatial-temporal noise distribution.
///
/// This file contains the definition of the Localization class, which provides a dynamic interface
/// for managing noise localization strategies in FaultSim simulations. The class acts as a factory
/// that dynamically selects and instantiates specific localization implementations including
/// circuit-level, code-capacity, and phenomenological models, enabling control over
/// noise homogeneity across qubits, time, space, and quantum gates.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef LOCALIZATION_HPP
#define LOCALIZATION_HPP

#include <Simulation/Utility/Utility.hpp>

#include <array>
#include <memory>
#include <string>
#include <unordered_map>

#include "CircuitLevel.hpp"
#include "CodeCapacity.hpp"
#include "GateLevel.hpp"
#include "LocalizationFile.hpp"
#include "LocalizationBase.hpp"
#include "Phenomenological.hpp"
//*************************************************//
// ^^^Include additional localization files here ///
//*************************************************//

////////////////////////////////////////////////////////////
/// @brief Localization submodule names accepted by dynamic localization construction.
////////////////////////////////////////////////////////////
inline const std::array<std::string, 5> LOCALIZATION_SUBMODULES = {
    "CircuitLevel",
    "GateLevel",
    "CodeCapacity",
    "Phenomenological",
    "LocalizationFile",
};

////////////////////////////////////////////////////////////
/// @class Localization
/// @brief Encapsulates different noise localization strategies for simulation.
///
/// The Localization class allows users to select and configure various noise
/// localization strategies for use in quantum error correction or noise modeling.
/// It holds a unique pointer to an object derived from LocalizationBase,
/// representing the chosen localization scheme.
////////////////////////////////////////////////////////////
class Localization {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an empty localization wrapper with no selected strategy.
    ////////////////////////////////////////////////////////////
    Localization() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a Localization object with the specified localization scheme.
    ///
    /// This constructor initializes the Localization object based on the provided
    /// localization scheme and configuration arguments.
    ///
    /// @param localizationScheme The localization scheme to be used, formatted as
    ///                           "LocalizationType(args)" (e.g., "CircuitLevel(param1)").
    /// @throws std::invalid_argument If the specified localization type is not implemented.
    ////////////////////////////////////////////////////////////
    Localization(
        const std::string& localizationScheme);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Constructs a unique identifier string for a noise localization scheme.
    ///
    /// Converts a localization scheme name or configuration into a standardized string suitable
    /// for use in file and directory names, as well as plot labels. Each localization scheme
    /// receives a unique, consistent identifier for tracking in the simulation workflow.
    ///
    /// Note:
    ///   - Supported localization schemes may include parameters and are normalized into canonical
    ///     identifiers by scheme-specific argument-format handlers.
    ///   - If you add new localization schemes with parameters, update this function so identifier
    ///     normalization remains stable for file naming and plotting labels.
    ///
    /// @param localizationScheme Name or configuration string of the localization scheme.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return Unique localization identifier string.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string ConstructLocalizationIdentifier(
        const std::string& localizationScheme,
        bool filesystemSafe = false);

    ////////////////////////////////////////////////////////////
    /// @brief Copy Constructor.
    ///
    /// This constructor initializes the Localization object based on
    /// an existing Localization object.
    ///
    /// @param other The Localization object to be copied.
    ////////////////////////////////////////////////////////////
    Localization(const Localization& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment operator.
    ///
    /// This operator copies an existing Localization object into this
    /// Localization object.
    ///
    /// @param other The Localization object to be copied.
    /// @return Reference to this Localization object.
    ////////////////////////////////////////////////////////////
    Localization& operator=(const Localization& other);

    ////////////////////////////////////////////////////////////
    /// @brief Move constructor.
    ///
    /// Moves localization implementation ownership into this wrapper.
    ///
    /// @param other Localization wrapper whose implementation ownership is transferred.
    ////////////////////////////////////////////////////////////
    Localization(Localization&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Move assignment operator.
    ///
    /// Moves localization implementation ownership into this wrapper.
    ///
    /// @return Reference to this Localization object.
    ////////////////////////////////////////////////////////////
    Localization& operator=(Localization&&) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Provides access to the underlying LocalizationBase instance.
    ///
    /// This overload of `operator()` returns a reference to the
    /// contained LocalizationBase object, allowing callers to invoke
    /// its methods via dot-syntax (e.g. `loc().SomeMethod()`).
    ///
    /// @return Reference to the underlying LocalizationBase object.
    /// @throws std::runtime_error if the Localization has not been initialized.
    ////////////////////////////////////////////////////////////
    LocalizationBase& operator()();

    ////////////////////////////////////////////////////////////
    /// @brief Provides read-only access to the underlying LocalizationBase instance.
    ///
    /// This const overload of `operator()` returns a const reference
    /// to the contained LocalizationBase, for calling only `const`-qualified methods.
    ///
    /// @return Const reference to the underlying LocalizationBase object.
    /// @throws std::runtime_error if the Localization has not been initialized.
    ////////////////////////////////////////////////////////////
    const LocalizationBase& operator()() const;

  private:
    ///////////////////////////////////////////
    /// Unique pointer to the localization implementation.
    ///////////////////////////////////////////
    std::unique_ptr<LocalizationBase> localizationBase;
};

#endif  // LOCALIZATION_HPP
