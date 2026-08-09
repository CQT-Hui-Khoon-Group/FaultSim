////////////////////////////////////////////////////////////
/// @file FourTwoTwoCodeTestProbe.hpp
/// @brief Test-only controllable acceptance probe for FourTwoTwoCode.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FOURTWOTWOCODETESTPROBE_HPP
#define FOURTWOTWOCODETESTPROBE_HPP

#include <Simulation/Encoding/FourTwoTwoCode.hpp>

#include <cstddef>

////////////////////////////////////////////////////////////
/// @class FourTwoTwoCodeTestProbe
/// @brief Test-only code that deterministically rejects a requested number of attempts.
////////////////////////////////////////////////////////////
class FourTwoTwoCodeTestProbe : public FourTwoTwoCode {
  public:
    /// @brief Constructs the parameter-free test probe.
    /// @param simulatorIdentifier Simulator backend identifier.
    explicit FourTwoTwoCodeTestProbe(
        const std::string& simulatorIdentifier = "StabilizerState");

    /// @brief Configures how many subsequent acceptance calls reject.
    /// @param rejectedAttempts Number of attempts to reject.
    void ForceRejectedAttempts(std::size_t rejectedAttempts);

    /// @brief Returns the number of acceptance-hook calls.
    /// @return Hook invocation count.
    std::size_t GetFinalizeAttemptCallCount() const;

    /// @brief Invokes the production two-check acceptance implementation.
    /// @param state Encoded simulator state.
    /// @param initialization Logical preparation reference.
    /// @return Production acceptance decision.
    bool CheckFourTwoTwoAcceptance(
        Simulator& state,
        const PauliEigenstate& initialization) const;

  protected:
    /// @brief Deterministically rejects the configured number of attempts.
    /// @param state Encoded simulator state.
    /// @param initialization Logical preparation reference.
    /// @return False until the configured rejection count is exhausted.
    bool FinalizeAttemptAndCheckAcceptance(
        Simulator& state,
        const PauliEigenstate& initialization) const override;

  private:
    /// @brief Remaining forced rejections.
    mutable std::size_t remainingRejectedAttempts = 0;
    /// @brief Total test-hook invocations.
    mutable std::size_t finalizeAttemptCallCount = 0;
};

#endif
