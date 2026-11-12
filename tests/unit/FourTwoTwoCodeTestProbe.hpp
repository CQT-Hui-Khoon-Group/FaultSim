////////////////////////////////////////////////////////////
/// @file FourTwoTwoCodeTestProbe.hpp
/// @brief Test-only controllable acceptance probe for FourTwoTwoCode.
///
/// Declares FourTwoTwoCodeTestProbe, a FourTwoTwoCode whose acceptance hook rejects a configured number of attempts
/// and records the faults of every attempt, so tests can drive the rejection loop. The code's circuits and checks stay
/// with FourTwoTwoCode.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef FOUR_TWO_TWO_CODE_TEST_PROBE_HPP
#define FOUR_TWO_TWO_CODE_TEST_PROBE_HPP

#include <Simulation/Encoding/FourTwoTwoCode.hpp>

#include <cstddef>

////////////////////////////////////////////////////////////
/// @class FourTwoTwoCodeTestProbe
/// @brief Test-only code that deterministically rejects a requested number of attempts.
////////////////////////////////////////////////////////////
class FourTwoTwoCodeTestProbe : public FourTwoTwoCode {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs the parameter-free test probe.
    ////////////////////////////////////////////////////////////
    FourTwoTwoCodeTestProbe();

    ////////////////////////////////////////////////////////////
    /// @brief Configures how many subsequent acceptance calls reject.
    ///
    /// @param rejectedAttempts Number of attempts to reject.
    ////////////////////////////////////////////////////////////
    void ForceRejectedAttempts(std::size_t rejectedAttempts);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of attempts evolved over all preparations since the last ForceRejectedAttempts call.
    ///
    /// @return Evolved attempt count.
    ////////////////////////////////////////////////////////////
    std::size_t GetTotalAttemptCount() const;

    ////////////////////////////////////////////////////////////
    /// @brief Sets deterministic rejections independently for every initialization.
    ///
    /// @param count Initial attempts rejected per initialization.
    ////////////////////////////////////////////////////////////
    void SetRejectionsPerInitialization(std::size_t count);

    ////////////////////////////////////////////////////////////
    /// @brief Overrides deterministic rejection count for one preparation.
    ///
    /// @param initialization Preparation to configure.
    /// @param count Initial rejected attempts.
    ////////////////////////////////////////////////////////////
    void SetRejectionsForInitialization(const PauliEigenstate& initialization, std::size_t count);

    ////////////////////////////////////////////////////////////
    /// @brief Returns every fault proposal evaluated for one preparation.
    ///
    /// @param initialization Preparation to inspect.
    /// @return Ordered evaluated configurations.
    ////////////////////////////////////////////////////////////
    const std::vector<SampledFaultConfiguration>& GetAttemptFaults(const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Sets the probability returned after deterministic rejections are exhausted.
    ///
    /// @param probability Acceptance probability, including invalid values for validation tests.
    ////////////////////////////////////////////////////////////
    void SetAcceptanceProbability(double probability);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the number of attempts made for a logical preparation.
    ///
    /// @param initialization Logical preparation to inspect.
    /// @return Attempt count, or zero when the initialization has not run.
    ////////////////////////////////////////////////////////////
    std::size_t GetAttemptCount(const PauliEigenstate& initialization) const;

    ////////////////////////////////////////////////////////////
    /// @brief Invokes the production two-check acceptance implementation.
    ///
    /// @param state Encoded simulator state.
    /// @param initialization Logical preparation reference.
    /// @param noise Noise configuration for the production hook.
    /// @return Probability of passing the ideal closing checks.
    ////////////////////////////////////////////////////////////
    double CheckFourTwoTwoAcceptance(Simulator& state, const PauliEigenstate& initialization, Noise& noise) const;

  protected:
    ////////////////////////////////////////////////////////////
    /// @brief Evolves an attempt and deterministically rejects the configured number of calls.
    ///
    /// @param state Encoded simulator state.
    /// @param initialization Logical preparation reference.
    /// @param faultConfiguration Sampled faults passed to the default body evolution.
    /// @param noise Configured noise.
    /// @param endingCycleIndex Exclusive body end.
    /// @return Zero until deterministic rejections are exhausted, then the configured probability.
    ////////////////////////////////////////////////////////////
    double EvolveAttemptAndConditionOnAcceptance(
        Simulator& state,
        const PauliEigenstate& initialization,
        const SampledFaultConfiguration& faultConfiguration,
        Noise& noise,
        std::size_t endingCycleIndex) const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Remaining forced rejections.
    ////////////////////////////////////////////////////////////
    mutable std::size_t remainingRejectedAttempts = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Attempts evolved over all preparations since the last ForceRejectedAttempts call.
    ////////////////////////////////////////////////////////////
    mutable std::size_t totalAttemptCount = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Initial attempts rejected separately for each logical preparation.
    ////////////////////////////////////////////////////////////
    std::size_t rejectionsPerInitialization = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Probability returned for attempts after deterministic rejections.
    ////////////////////////////////////////////////////////////
    double acceptanceProbability = 1.0;

    ////////////////////////////////////////////////////////////
    /// @brief Attempt counts keyed by logical preparation.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<PauliEigenstate, std::size_t, ProjectHash<PauliEigenstate>> attemptCounts;

    ////////////////////////////////////////////////////////////
    /// @brief Rejection-count overrides keyed by logical preparation.
    ////////////////////////////////////////////////////////////
    std::unordered_map<PauliEigenstate, std::size_t, ProjectHash<PauliEigenstate>> rejectionOverrides;

    ////////////////////////////////////////////////////////////
    /// @brief Sampled fault proposals observed for each logical preparation.
    ////////////////////////////////////////////////////////////
    mutable std::unordered_map<PauliEigenstate, std::vector<SampledFaultConfiguration>, ProjectHash<PauliEigenstate>>
        attemptFaults;
};

#endif  // FOUR_TWO_TWO_CODE_TEST_PROBE_HPP
