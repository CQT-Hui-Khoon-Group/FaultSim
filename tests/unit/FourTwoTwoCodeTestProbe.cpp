////////////////////////////////////////////////////////////
/// @file FourTwoTwoCodeTestProbe.cpp
/// @brief Implementation of the FourTwoTwoCode acceptance test probe.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FourTwoTwoCodeTestProbe.hpp"

#include <Simulation/Simulator/Simulator.hpp>

FourTwoTwoCodeTestProbe::FourTwoTwoCodeTestProbe(
    const std::string& simulatorIdentifier)
    : FourTwoTwoCode({}, simulatorIdentifier) {}

void FourTwoTwoCodeTestProbe::ForceRejectedAttempts(
    const std::size_t rejectedAttempts) {
  remainingRejectedAttempts = rejectedAttempts;
  finalizeAttemptCallCount = 0;
}

std::size_t FourTwoTwoCodeTestProbe::GetFinalizeAttemptCallCount() const {
  return finalizeAttemptCallCount;
}

bool FourTwoTwoCodeTestProbe::CheckFourTwoTwoAcceptance(
    Simulator& state,
    const PauliEigenstate& initialization) const {
  return FourTwoTwoCode::FinalizeAttemptAndCheckAcceptance(state, initialization);
}

bool FourTwoTwoCodeTestProbe::FinalizeAttemptAndCheckAcceptance(
    Simulator& state,
    const PauliEigenstate& initialization) const {
  (void)(state);
  (void)(initialization);
  ++finalizeAttemptCallCount;
  if (remainingRejectedAttempts > 0) {
    --remainingRejectedAttempts;
    return false;
  }
  return true;
}
