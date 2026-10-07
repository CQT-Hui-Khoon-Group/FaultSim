////////////////////////////////////////////////////////////
/// @file Simulator.cpp
/// @brief Runtime facade over registered quantum-simulation backends.
///
/// Selects the configured backend and forwards state, gate, measurement and
/// noise operations through SimulatorBase. Copying the facade clones its backend
/// state rather than sharing a mutable quantum register.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "Simulator.hpp"

#include <Simulation/Simulator/DensityMatrix.hpp>
#include <Simulation/Simulator/StabilizerState.hpp>
#include <Simulation/Simulator/StateVector.hpp>
#include <Simulation/Simulator/FrameFactoredStateVector.hpp>
#include <Simulation/Utility/Utility.hpp>

#include <stdexcept>

Simulator::Simulator(const std::string& simulatorIdentifier, const uint64_t numQubits, std::mt19937 rng)
    : simulatorIdentifier(simulatorIdentifier) {
  if (simulatorIdentifier == "StabilizerState") {
    backend = std::make_unique<StabilizerState>(numQubits, std::move(rng));
  } else if (simulatorIdentifier == "StateVector") {
    backend = std::make_unique<StateVector>(numQubits, std::move(rng));
  } else if (simulatorIdentifier == "DensityMatrix") {
    backend = std::make_unique<DensityMatrix>(numQubits, std::move(rng));
  } else if (simulatorIdentifier == "FrameFactoredStateVector") {
    backend = std::make_unique<FrameFactoredStateVector>(numQubits, std::move(rng));
  } else {
    throw std::invalid_argument(
        "Simulator: unknown simulator identifier '" + simulatorIdentifier +
        "' (expected StabilizerState, StateVector, DensityMatrix, or FrameFactoredStateVector)");
  }
}

Simulator::Simulator(const Simulator& other)
    : simulatorIdentifier(other.simulatorIdentifier), backend(other.backend ? other.backend->Clone() : nullptr) {
}

Simulator& Simulator::operator=(const Simulator& other) {
  if (this == &other) {
    return *this;
  }
  simulatorIdentifier = other.simulatorIdentifier;
  if (other.backend) {
    backend = other.backend->Clone();
  } else {
    backend.reset();
  }
  return *this;
}

void Simulator::ReseedMeasurementRNG(const std::optional<std::uint64_t> seed) {
  EnsureHasBackend();
  backend->ReseedMeasurementRNG(seed);
}

bool Simulator::HasBackend() const noexcept {
  return backend != nullptr;
}

void Simulator::EnsureHasBackend() const {
  if (!backend) {
    throw std::logic_error("Simulator: no backend (default-constructed, moved-from, or copied from empty)");
  }
}

SimulatorBase& Simulator::operator()() {
  EnsureHasBackend();
  return *backend;
}

const SimulatorBase& Simulator::operator()() const {
  EnsureHasBackend();
  return *backend;
}

const std::string& Simulator::GetSimulatorIdentifier() const {
  return simulatorIdentifier;
}

std::string Simulator::ConstructSimulatorIdentifier(const std::string& simulatorIdentifier, bool filesystemSafe) {
  if (!filesystemSafe) {
    return simulatorIdentifier;
  }
  return FilesystemPathSanitizer(simulatorIdentifier);
}
