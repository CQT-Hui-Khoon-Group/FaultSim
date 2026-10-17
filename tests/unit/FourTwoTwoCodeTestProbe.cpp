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

void FourTwoTwoCodeTestProbe::SetRejectionsPerInitialization(const std::size_t count) {
  rejectionsPerInitialization = count;
  attemptCounts.clear();
}

void FourTwoTwoCodeTestProbe::SetAcceptanceProbability(const double probability) {
  acceptanceProbability = probability;
}

void FourTwoTwoCodeTestProbe::SetRejectionsForInitialization(const PauliEigenstate& initialization, std::size_t count) {
  rejectionOverrides[initialization] = count;
}

const std::vector<SampledFaultConfiguration>& FourTwoTwoCodeTestProbe::GetAttemptFaults(const PauliEigenstate& initialization) const {
  return attemptFaults.at(initialization);
}

std::size_t FourTwoTwoCodeTestProbe::GetAttemptCount(const PauliEigenstate& initialization) const {
  const auto found = attemptCounts.find(initialization);
  return found == attemptCounts.end() ? 0 : found->second;
}

double FourTwoTwoCodeTestProbe::CheckFourTwoTwoAcceptance(
    Simulator& state,
    const PauliEigenstate& initialization,
    Noise& noise) const {
  return FourTwoTwoCode::EvolveAttemptAndConditionOnAcceptance(state, initialization, {}, noise, 0);
}

double FourTwoTwoCodeTestProbe::EvolveAttemptAndConditionOnAcceptance(
    Simulator& state,
    const PauliEigenstate& initialization,
    const SampledFaultConfiguration& faultConfiguration,
    Noise& noise,
    const std::size_t endingCycleIndex) const {
  ErrorCorrectionCodeBase::EvolveAttemptAndConditionOnAcceptance(
      state, initialization, faultConfiguration, noise, endingCycleIndex);
  ++finalizeAttemptCallCount;
  attemptFaults[initialization].push_back(faultConfiguration);
  const auto override = rejectionOverrides.find(initialization);
  const auto rejected = (override == rejectionOverrides.end() ? rejectionsPerInitialization : override->second);
  if (++attemptCounts[initialization] <= rejected) {
    return 0.0;
  }
  if (remainingRejectedAttempts > 0) {
    --remainingRejectedAttempts;
    return 0.0;
  }
  return acceptanceProbability;
}
