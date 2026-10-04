////////////////////////////////////////////////////////////
/// @file stabilizer_test_helpers.hpp
/// @brief Exact stabilizer-state comparison shared by simulator regression tests.
///
/// Test-only overlap uses sequential commuting-projector probabilities instead
/// of the removed canonical-row similarity score. Production estimation does
/// not depend on this helper.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef STABILIZER_TEST_HELPERS_HPP
#define STABILIZER_TEST_HELPERS_HPP

#include <Simulation/Simulator/StabilizerState.hpp>

////////////////////////////////////////////////////////////
/// @brief Test copy exposing every physical index through a canonical coordinate.
///
/// Direct indexed gates do not register layout coordinates. Canonicalizing only
/// the copied metadata makes those wires visible to the public stabilizer query
/// without changing the quantum state or the original simulator.
////////////////////////////////////////////////////////////
class StabilizerTestCoordinateState : public StabilizerState {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Copies the state and replaces coordinate metadata with physical-index order.
    ///
    /// @param source State whose physical register is compared.
    ////////////////////////////////////////////////////////////
    explicit StabilizerTestCoordinateState(const StabilizerState& source);
};

////////////////////////////////////////////////////////////
/// @brief Computes the exact magnitude of a pure stabilizer-state overlap.
///
/// Projects a copy of the first state onto the second state's independent signed
/// stabilizers, retaining conditional probabilities. Does not enumerate state vectors.
///
/// @param first State to project; left unchanged.
/// @param second Reference state on the same physical-index register; left unchanged.
/// @return Absolute overlap, or zero for different register widths.
////////////////////////////////////////////////////////////
double GetStabilizerTestOverlap(const StabilizerState& first, const StabilizerState& second);

#endif  // STABILIZER_TEST_HELPERS_HPP
