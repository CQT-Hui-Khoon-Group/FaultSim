////////////////////////////////////////////////////////////
/// @file OperationBatch.hpp
/// @brief Ordered fallback for composite operations with overlapping targets.
////////////////////////////////////////////////////////////
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace OperationBatch {
////////////////////////////////////////////////////////////
/// @brief Whether any physical target occurs more than once in an ordered batch.
/// Small batches avoid allocation; larger batches use a linear-time hash lookup.
////////////////////////////////////////////////////////////
inline bool HasRepeatedTargets(const std::vector<std::uint64_t>& targets) {
  if (targets.size() <= 8) {
    for (auto it = targets.begin(); it != targets.end(); ++it)
      if (std::find(targets.begin(), it, *it) != it) return true;
    return false;
  }
  std::unordered_set<std::uint64_t> seen;
  seen.reserve(targets.size());
  for (const auto target : targets) if (!seen.insert(target).second) return true;
  return false;
}

////////////////////////////////////////////////////////////
/// @brief Validates complete, non-self pairs before execution; different pairs may overlap.
/// @throws std::invalid_argument If a pair is incomplete or uses the same target twice.
////////////////////////////////////////////////////////////
inline void ValidatePairs(const std::vector<std::uint64_t>& targets) {
  if (targets.size() % 2 != 0) throw std::invalid_argument("Paired operation requires an even target count.");
  for (std::size_t i = 0; i < targets.size(); i += 2)
    if (targets[i] == targets[i + 1]) throw std::invalid_argument("Pair targets must be distinct.");
}

////////////////////////////////////////////////////////////
/// @brief Runs complete one- or two-qubit occurrences in order when their supports overlap.
/// Returns false without executing disjoint batches, leaving their existing fast path intact.
/// @param targets Ordered physical targets, grouped into consecutive occurrences.
/// @param width One for single-qubit operations or two for paired operations.
/// @param apply Callback applying one complete occurrence, not one decomposition primitive.
/// @return Whether the overlapping batch was executed.
////////////////////////////////////////////////////////////
template <typename Apply>
bool ApplySequentiallyIfOverlapping(const std::vector<std::uint64_t>& targets,
    std::size_t width, Apply apply) {
  if (width == 2) ValidatePairs(targets);
  else if (width != 1) throw std::invalid_argument("Unsupported operation batch width.");
  if (!HasRepeatedTargets(targets)) return false;
  for (std::size_t i = 0; i < targets.size(); i += width)
    apply(std::vector<std::uint64_t>(targets.begin() + i, targets.begin() + i + width));
  return true;
}
} // namespace OperationBatch
