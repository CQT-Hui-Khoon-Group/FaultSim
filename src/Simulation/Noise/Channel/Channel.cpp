////////////////////////////////////////////////////////////
/// @file Channel.cpp
/// @brief Implementation of the Channel class for dynamic quantum noise channel management.
///
/// This file contains the implementation of the Channel class methods,
/// which provides a dynamic interface for managing quantum noise channels
/// in FaultSim simulations.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Channel.hpp"

#include "AmplitudeDamping.hpp"
#include "Composition.hpp"
#include "Depolarizing.hpp"
#include "Mixture.hpp"
#include "Nonunitary.hpp"
#include "NonunitaryWithFixedRatios.hpp"
#include "NonunitaryWithDilutedUnitaryKraus.hpp"
#include "NonunitaryWithUnitaryKraus.hpp"
#include "PauliTwirling.hpp"
#include "StochasticStabilizer.hpp"
#include "Unitary.hpp"

Channel::Channel(
    const std::string& channelScheme,
    const std::tuple<double, double, std::size_t>& noiseRange) {
  auto channelIdentifier = ConstructChannelIdentifier(channelScheme);
  auto [channelType, channelArgs] = ParseParameterizedIdentifier(channelIdentifier);

  if (channelType == "Depolarizing") {
    channelBase = std::make_unique<Depolarizing>(channelArgs, noiseRange);
  } else if (channelType == "AmplitudeDamping") {
    channelBase = std::make_unique<AmplitudeDamping>(channelArgs, noiseRange);
  } else if (channelType == "Unitary") {
    channelBase = std::make_unique<Unitary>(channelArgs, noiseRange);
  } else if (channelType == "Nonunitary") {
    channelBase = std::make_unique<Nonunitary>(channelArgs, noiseRange);
  } else if (channelType == "NonunitaryWithFixedRatios") {
    channelBase = std::make_unique<NonunitaryWithFixedRatios>(channelArgs, noiseRange);
  } else if (channelType == "NonunitaryWithDilutedUnitaryKraus") {
    channelBase = std::make_unique<NonunitaryWithDilutedUnitaryKraus>(channelArgs, noiseRange);
  } else if (channelType == "NonunitaryWithUnitaryKraus") {
    channelBase = std::make_unique<NonunitaryWithUnitaryKraus>(channelArgs, noiseRange);
  } else if (channelType == "StochasticStabilizer") {
    channelBase = std::make_unique<StochasticStabilizer>(channelArgs, noiseRange);
  } else if (channelType == "Mixture") {
    channelBase = std::make_unique<Mixture>(channelArgs, noiseRange);
  } else if (channelType == "Composition") {
    channelBase = std::make_unique<Composition>(channelArgs, noiseRange);
  } else if (channelType == "PauliTwirling") {
    channelBase = std::make_unique<PauliTwirling>(channelArgs, noiseRange);
  }
  ////////////////////////////////////////////////////////////
  ///*************************************///
  ///     Add more channel types here     ///
  ///*************************************///
  /// else if (channelType == "otherChannel") {
  ///   channelBase = std::make_unique<otherChannel>(channelArgs);
  /// }
  ///*************************************///
  ////////////////////////////////////////////////////////////
  else {
    throw std::invalid_argument(
        "The specified channel '" + channelScheme +
        "' is not implemented.\n"
        "Please check the file src/Simulation/Noise/Channel/Channel.hpp to ensure\n"
        "the specified channel is registered.\n");
  }
}

std::string Channel::ConstructChannelIdentifier(
    const std::string& channelName,
    bool filesystemSafe) {
  auto [channelType, channelArgs] = ParseParameterizedIdentifier(channelName);

  std::string channelIdentifier = channelType;
  if (channelType == "Depolarizing") {
    channelArgs = Depolarizing::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "AmplitudeDamping") {
    channelArgs = AmplitudeDamping::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "Unitary") {
    channelArgs = Unitary::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "Nonunitary") {
    channelArgs = Nonunitary::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "NonunitaryWithFixedRatios") {
    channelArgs = NonunitaryWithFixedRatios::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "NonunitaryWithDilutedUnitaryKraus") {
    channelArgs = NonunitaryWithDilutedUnitaryKraus::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "NonunitaryWithUnitaryKraus") {
    channelArgs = NonunitaryWithUnitaryKraus::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "StochasticStabilizer") {
    channelArgs = StochasticStabilizer::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "Mixture") {
    channelArgs = Mixture::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "Composition") {
    channelArgs = Composition::NormalizeArgumentFormat(channelArgs);
  } else if (channelType == "PauliTwirling") {
    channelArgs = PauliTwirling::NormalizeArgumentFormat(channelArgs);
  }
  return ConstructParameterizedIdentifier(channelIdentifier, channelArgs, "()", filesystemSafe);
}

Channel::Channel(
    const Channel& other) {
  channelBase = nullptr;
  if (other.channelBase) {
    channelBase = other.channelBase->Clone();
  }
}

Channel& Channel::operator=(
    const Channel& other) {
  if (this != &other) {
    channelBase.reset();
    if (other.channelBase) {
      channelBase = other.channelBase->Clone();
    }
  }
  return *this;
}

ChannelBase& Channel::operator()() {
  if (!channelBase) {
    throw std::runtime_error("Channel is not initialized.");
  }
  return *channelBase;
}

const ChannelBase& Channel::operator()() const {
  if (!channelBase) {
    throw std::runtime_error("Channel is not initialized.");
  }
  return *channelBase;
}
