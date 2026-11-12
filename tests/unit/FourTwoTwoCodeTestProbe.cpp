////////////////////////////////////////////////////////////
/// @file FourTwoTwoCodeTestProbe.cpp
/// @brief Implementation of the FourTwoTwoCode acceptance test probe.
///
/// Defines the probe's setters and counters and its acceptance override, which runs the base body evolution, records
/// the attempt's faults and returns zero while forced rejections remain.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "FourTwoTwoCodeTestProbe.hpp"

#include <Simulation/Simulator/Simulator.hpp>

FourTwoTwoCodeTestProbe::FourTwoTwoCodeTestProbe() : FourTwoTwoCode({}) {
}

void FourTwoTwoCodeTestProbe::ForceRejectedAttempts(const std::size_t rejectedAttempts) {
  remainingRejectedAttempts = rejectedAttempts;
  totalAttemptCount = 0;
}

std::size_t FourTwoTwoCodeTestProbe::GetTotalAttemptCount() const {
  return totalAttemptCount;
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

const std::vector<SampledFaultConfiguration>& FourTwoTwoCodeTestProbe::GetAttemptFaults(
    const PauliEigenstate& initialization) const {
  return attemptFaults.at(initialization);
}

std::size_t FourTwoTwoCodeTestProbe::GetAttemptCount(const PauliEigenstate& initialization) const {
  const auto found = attemptCounts.find(initialization);
  return (found == attemptCounts.end()) ? 0 : found->second;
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
  ++totalAttemptCount;
  attemptFaults[initialization].push_back(faultConfiguration);
  const auto override = rejectionOverrides.find(initialization);
  const auto rejected = ((override == rejectionOverrides.end()) ? rejectionsPerInitialization : override->second);
  if (++attemptCounts[initialization] <= rejected) {
    return 0.0;
  }
  if (remainingRejectedAttempts > 0) {
    --remainingRejectedAttempts;
    return 0.0;
  }
  return acceptanceProbability;
}
