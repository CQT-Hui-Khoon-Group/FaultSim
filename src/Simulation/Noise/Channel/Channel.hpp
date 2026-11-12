////////////////////////////////////////////////////////////
/// @file Channel.hpp
/// @brief Dynamic interface for quantum noise channel management and precise noise description.
///
/// This file defines the runtime channel facade. It normalizes channel identifiers,
/// constructs registered `ChannelBase` implementations, and provides uniform access
/// to channel distributions, metrics, and representations.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef CHANNEL_HPP
#define CHANNEL_HPP

#include <Simulation/Utility/Utility.hpp>

#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "ChannelBase.hpp"

////////////////////////////////////////////////////////////
/// @brief Channel submodule names accepted by dynamic channel construction.
////////////////////////////////////////////////////////////
inline const std::array<std::string, 12> CHANNEL_SUBMODULES = {
    "Depolarizing",
    "AmplitudeDamping",
    "Unitary",
    "Nonunitary",
    "NonunitaryWithFixedRatios",
    "NonunitaryWithDilutedUnitaryKraus",
    "NonunitaryWithUnitaryKraus",
    "StochasticStabilizer",
    "Mixture",
    "JointComposition",
    "ScaledComposition",
    "PauliTwirling",
};

////////////////////////////////////////////////////////////
/// @class Channel
/// @brief Encapsulates different quantum noise channels for simulation.
///
/// The Channel class allows users to select and configure various noise
/// channels used in quantum error correction or noise modeling. It holds
/// a unique pointer to an object derived from ChannelBase, representing
/// the selected noise channel.
///
/// A new channel is registered in this file and Channel.cpp: its name in CHANNEL_SUBMODULES, its header include in
/// Channel.cpp, and branches in the constructor and in ConstructChannelIdentifier, which applies the channel's
/// NormalizeArgumentFormat().
////////////////////////////////////////////////////////////
class Channel {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an empty channel wrapper with no selected implementation.
    ////////////////////////////////////////////////////////////
    Channel() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a Channel object from a channel specification.
    ///
    /// This constructor initializes the Channel object based on the provided
    /// channel specification and implementation-specific arguments.
    ///
    /// @param channelScheme Registered channel identifier and optional arguments.
    /// @param noiseRange Configured physical noise-parameter range; stored for GetChannelInfidelityRange() only.
    /// @param referenceMetric Default child metric for ScaledComposition without an
    ///        explicit metric prefix; ignored by other channel types.
    /// @throws std::invalid_argument If the specified channel type is not implemented.
    ////////////////////////////////////////////////////////////
    Channel(
        const std::string& channelScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& referenceMetric = "ChannelInfidelity(WRST)");

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a unique identifier string for a quantum noise channel.
    ///
    /// Applies the registered type's argument normalization and optionally sanitizes for paths.
    /// Unknown type names pass through this helper and are rejected by channel construction.
    ///
    /// @param channelName Name or configuration string of the noise channel.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return Unique channel identifier string.
    ////////////////////////////////////////////////////////////
    static std::string ConstructChannelIdentifier(const std::string& channelName, bool filesystemSafe = false);

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor.
    ///
    /// This constructor initializes the Channel object based on
    /// an existing Channel object.
    ///
    /// @param other The Channel object to be copied.
    ////////////////////////////////////////////////////////////
    Channel(const Channel& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment operator.
    ///
    /// This operator copies an existing Channel object into this
    /// Channel object.
    ///
    /// @param other The Channel object to be copied.
    /// @return Reference to this Channel object.
    ////////////////////////////////////////////////////////////
    Channel& operator=(const Channel& other);

    ////////////////////////////////////////////////////////////
    /// @brief Move constructor.
    ///
    /// Moves channel ownership into this wrapper.
    ///
    /// @param other Channel wrapper whose implementation ownership is transferred.
    ////////////////////////////////////////////////////////////
    Channel(Channel&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Move assignment operator.
    ///
    /// Moves channel ownership into this wrapper.
    ///
    /// @param other Channel wrapper whose implementation is transferred.
    /// @return Reference to this Channel.
    ////////////////////////////////////////////////////////////
    Channel& operator=(Channel&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Provides access to the underlying ChannelBase instance.
    ///
    /// This overload of `operator()` returns a reference to the
    /// contained ChannelBase object, allowing callers to invoke
    /// its methods via dot-syntax (e.g. `ch().SomeMethod()`).
    ///
    /// @return Reference to the underlying ChannelBase object.
    /// @throws std::runtime_error If the Channel has not been initialized.
    ////////////////////////////////////////////////////////////
    ChannelBase& operator()();

    ////////////////////////////////////////////////////////////
    /// @brief Provides read-only access to the underlying ChannelBase instance.
    ///
    /// This const overload of `operator()` returns a const reference
    /// to the contained ChannelBase, for calling only `const`-qualified methods.
    ///
    /// @return Const reference to the underlying ChannelBase object.
    /// @throws std::runtime_error If the Channel has not been initialized.
    ////////////////////////////////////////////////////////////
    const ChannelBase& operator()() const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Unique pointer to the channel implementation.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<ChannelBase> channelBase;
};

#endif  // CHANNEL_HPP
