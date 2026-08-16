////////////////////////////////////////////////////////////
/// @file Channel.hpp
/// @brief Dynamic interface for quantum noise channel management and precise noise description.
///
/// This file contains the definition of the Channel class, which provides a dynamic interface
/// for managing quantum noise channels in FaultSim simulations. The class acts as a factory
/// that dynamically selects and instantiates `Depolarizing`, `AmplitudeDamping`, `Unitary`,
/// `Nonunitary`, `NonunitaryWithFixedRatios`, `NonunitaryWithUnitaryKraus`,
/// `NonunitaryWithDilutedUnitaryKraus`, `StochasticStabilizer`, `Mixture`,
/// `Composition`, and `PauliTwirling` channels, enabling precise descriptions
/// of quantum noise processes for error-correction and mitigation studies.
///
/// Author: Mark Myers II with the aid of Cursor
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
inline const std::array<std::string, 11> CHANNEL_SUBMODULES = {
    "Depolarizing",
    "AmplitudeDamping",
    "Unitary",
    "Nonunitary",
    "NonunitaryWithFixedRatios",
    "NonunitaryWithDilutedUnitaryKraus",
    "NonunitaryWithUnitaryKraus",
    "StochasticStabilizer",
    "Mixture",
    "Composition",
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
////////////////////////////////////////////////////////////
class Channel {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs an empty channel wrapper with no selected implementation.
    ////////////////////////////////////////////////////////////
    Channel() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Constructs a Channel object with the specified noise scheme.
    ///
    /// This constructor initializes the Channel object based on the provided
    /// noise channel scheme and configuration arguments.
    ///
    /// @param channelScheme The noise scheme to be used, formatted as
    ///                      "ChannelType(args)" (e.g., "Depolarizing(X:1|Y:1|Z:1)").
    /// @param noiseRange Configured physical noise-parameter range used by channel-strength solvers.
    /// @throws std::invalid_argument If the specified channel type is not implemented.
    ////////////////////////////////////////////////////////////
    Channel(
        const std::string& channelScheme,
        const std::tuple<double, double, std::size_t>& noiseRange);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Constructs a unique identifier string for a quantum noise channel.
    ///
    /// Converts a channel name or configuration into a standardized string suitable for use
    /// in filenames, directories, and plotting. Each channel type receives a
    /// unique and consistent identifier across the simulation workflow.
    ///
    /// @param channelName Name or configuration string of the noise channel.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return Unique channel identifier string.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string ConstructChannelIdentifier(
        const std::string& channelName,
        bool filesystemSafe = false);

    ////////////////////////////////////////////////////////////
    /// @brief Copy Constructor
    ///
    /// This constructor initializes the Channel object based on
    /// an existing Channel object.
    ///
    /// @param other The Channel object to be copied.
    ////////////////////////////////////////////////////////////
    Channel(const Channel& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment operator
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
    /// @return Reference to this Channel.
    ////////////////////////////////////////////////////////////
    Channel& operator=(Channel&&) noexcept = default;

    //////////////////////////////////////////////////////////
    /// @brief Provides access to the underlying ChannelBase instance.
    ///
    /// This overload of `operator()` returns a reference to the
    /// contained ChannelBase object, allowing callers to invoke
    /// its methods via dot-syntax (e.g. `ch().SomeMethod()`).
    ///
    /// @return Reference to the underlying ChannelBase object.
    /// @throws std::runtime_error if the Channel has not been initialized.
    //////////////////////////////////////////////////////////
    ChannelBase& operator()();

    //////////////////////////////////////////////////////////
    /// @brief Provides read-only access to the underlying ChannelBase instance.
    ///
    /// This const overload of `operator()` returns a const reference
    /// to the contained ChannelBase, for calling only `const`-qualified methods.
    ///
    /// @return Const reference to the underlying ChannelBase object.
    /// @throws std::runtime_error if the Channel has not been initialized.
    //////////////////////////////////////////////////////////
    const ChannelBase& operator()() const;

  private:
    ///////////////////////////////////////////
    /// Unique pointer to the channel implementation.
    ///////////////////////////////////////////
    std::unique_ptr<ChannelBase> channelBase;
};

#endif  // CHANNEL_HPP
