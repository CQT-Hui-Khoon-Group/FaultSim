////////////////////////////////////////////////////////////
/// @file Localization.hpp
/// @brief Dynamic interface for noise localization strategies and spatial-temporal noise distribution.
///
/// This file defines the runtime localization facade. It normalizes localization identifiers,
/// constructs registered `LocalizationBase` implementations, and provides uniform access to
/// policies that place channel instances across circuit locations.
///
/// Author: Mark Myers II with the aid of Codex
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
#include "LocalizationBase.hpp"
#include "LocalizationFile.hpp"
#include "Phenomenological.hpp"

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
///
/// A new localization is registered in this file and Localization.cpp: its header include and its name in
/// LOCALIZATION_SUBMODULES, and branches in the constructor and in ConstructLocalizationIdentifier, which applies
/// the localization's NormalizeArgumentFormat().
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
    /// @param localizationScheme Registered identifier and optional arguments; empty selects CircuitLevel.
    /// @throws std::invalid_argument If the specified localization type is not implemented.
    ////////////////////////////////////////////////////////////
    Localization(const std::string& localizationScheme);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a unique identifier string for a noise localization scheme.
    ///
    /// Normalizes arguments for registered schemes and optionally sanitizes the result for paths.
    /// An empty scheme selects CircuitLevel. Unknown scheme names are preserved here and rejected
    /// only when constructing the localization implementation.
    ///
    /// When adding a localization scheme with parameters, add its argument normalization here so identifiers
    /// stay stable for file names and plot labels.
    ///
    /// @param localizationScheme Name or configuration string of the localization scheme.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return Unique localization identifier string.
    ////////////////////////////////////////////////////////////
    static std::string ConstructLocalizationIdentifier(
        const std::string& localizationScheme,
        bool filesystemSafe = false);

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor.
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
    /// @param other Localization wrapper whose implementation is transferred.
    /// @return Reference to this Localization object.
    ////////////////////////////////////////////////////////////
    Localization& operator=(Localization&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Provides access to the underlying LocalizationBase instance.
    ///
    /// This overload of `operator()` returns a reference to the
    /// contained LocalizationBase object, allowing callers to invoke
    /// its methods via dot-syntax (e.g. `loc().SomeMethod()`).
    ///
    /// @return Reference to the underlying LocalizationBase object.
    /// @throws std::runtime_error If the wrapper holds no localization implementation.
    ////////////////////////////////////////////////////////////
    LocalizationBase& operator()();

    ////////////////////////////////////////////////////////////
    /// @brief Provides read-only access to the underlying LocalizationBase instance.
    ///
    /// This const overload of `operator()` returns a const reference
    /// to the contained LocalizationBase, for calling only `const`-qualified methods.
    ///
    /// @return Const reference to the underlying LocalizationBase object.
    /// @throws std::runtime_error If the wrapper holds no localization implementation.
    ////////////////////////////////////////////////////////////
    const LocalizationBase& operator()() const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Unique pointer to the localization implementation.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<LocalizationBase> localizationBase;
};

#endif  // LOCALIZATION_HPP
