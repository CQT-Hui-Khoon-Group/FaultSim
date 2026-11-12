////////////////////////////////////////////////////////////
/// @file BellPair.hpp
/// @brief Two-qubit Bell preparation with implicit fidelity or explicit Pauli readout.
///
/// Declares the BellPair circuit, which parses its target and readout and builds one logical layout. Encoding,
/// noise and readout evaluation stay with the shared circuit components.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef BELL_PAIR_HPP
#define BELL_PAIR_HPP

#include "CircuitBase.hpp"

////////////////////////////////////////////////////////////
/// @class BellPair
/// @brief Prepares one of the four Bell states with a shared two-gate logical body.
///
/// The body applies H(0), then CNOT(0,1). Inputs 00, 10, 01 and 11 select
/// Phi+, Phi-, Psi+ and Psi-, respectively; bit order is logical qubit 0, then 1.
/// Each identifier represents exactly one preparation/readout configuration.
///
/// Omitted readout selects joint return to the input after ideal inversion,
/// or the encoding's equivalent joint projector. Return probability is evaluated jointly.
/// Explicit XX/YY/ZZ readouts instead return @f$q=(1+s\langle P\rangle)/2@f$,
/// where @f$s@f$ is the target's eigenvalue of @f$P@f$; every ideal target returns one.
///
/// Localization selects noisy preparation/analysis. Noisy fidelity analysis adds
/// the inverse body and Z measurements, so results include analysis errors;
/// ideal analysis is encoding-owned. Restart-based results condition on acceptance.
////////////////////////////////////////////////////////////
class BellPair : public CircuitBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs one Bell preparation and its requested readout.
    ///
    /// @param circuitIdentifier BellPair(target) or BellPair(target|P), where target is
    ///        Phi+, Phi-, Psi+ or Psi-, and P is XX, YY or ZZ. Bare BellPair and
    ///        BellPair() default to Phi+ with implicit fidelity readout.
    /// @param noiseScheme Configured channel and localization.
    /// @param noiseRange Tuple of minimum, maximum and resolution of the configured physical noise parameter.
    /// @param physicalMetric Physical metric represented by values in @p noiseRange.
    /// @param encodingScheme Encoding applied to both logical qubits.
    /// @param decoderNames Requested decoders.
    /// @param simulatorIdentifier Simulator backend identifier.
    /// @param quickSimulation Whether to enable encoding/decoding shortcuts that preserve expected results.
    /// @param noisePlacement Placement used for ordinary noisy operations.
    /// @param decompositionApproximationTolerance Relative Pauli transfer matrix (PTM) allowance for
    ///        stabilizer-channel quasi-distribution approximation.
    /// @throws std::invalid_argument If the target or explicit readout is invalid.
    ////////////////////////////////////////////////////////////
    BellPair(
        const std::string& circuitIdentifier,
        const std::string& noiseScheme,
        const std::tuple<double, double, std::size_t>& noiseRange,
        const std::string& physicalMetric,
        const std::string& encodingScheme,
        const std::vector<std::string>& decoderNames,
        const std::string& simulatorIdentifier,
        bool quickSimulation,
        NoisePlacement noisePlacement = NoisePlacement::AFTER,
        double decompositionApproximationTolerance = 0.0);

    ////////////////////////////////////////////////////////////
    /// @brief Validates arguments, defaulting an empty string to Phi+.
    ///
    /// Trims field whitespace; names are case-sensitive. Fidelity requires omission
    /// of the readout: an explicit Fidelity token or empty field after a pipe is invalid.
    ///
    /// @param args String inside BellPair(...), containing a target and optional |XX, |YY or |ZZ.
    /// @return Canonical inner arguments, without the BellPair(...) wrapper.
    /// @throws std::invalid_argument If the target is unknown or the text after a pipe is not XX, YY or ZZ.
    ////////////////////////////////////////////////////////////
    static std::string NormalizeArgumentFormat(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Returns the single normalized component identifier.
    ///
    /// @param args String inside BellPair(...), validated by NormalizeArgumentFormat.
    /// @return One-element vector containing the complete canonical BellPair(...) identifier.
    /// @throws std::invalid_argument If @p args contains an invalid target or readout.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentCircuitConfigurations(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Counts the two logical wires and H/CNOT body gates, excluding state preparation and measurement (SPAM).
    ///
    /// @param args String inside BellPair(...), validated by NormalizeArgumentFormat.
    /// @return Pair {2, 2}: logical qubit count, then nonidentity logical body gate count.
    /// @throws std::invalid_argument If @p args contains an invalid target or readout.
    ////////////////////////////////////////////////////////////
    static std::pair<std::size_t, std::size_t> GetLogicalQubitAndGateCount(const std::string& args);

    ////////////////////////////////////////////////////////////
    /// @brief Queries the selected signed Z preparations and terminal readout axis.
    ///
    /// Checks both wires at logical-template cycles 0 (preparation) and 3 (readout),
    /// not encoded-circuit indices. Fidelity uses Z; explicit readout uses its Pauli axis.
    ///
    /// @param args String inside BellPair(...), validated by NormalizeArgumentFormat.
    /// @param noise Noise model supplying localization; queried without modification.
    /// @return True when either wire's preparation or readout is localized as noisy,
    ///         independently of the current physical noise strength.
    /// @throws std::invalid_argument If @p args contains an invalid target or readout.
    ////////////////////////////////////////////////////////////
    static bool HasSPAMErrors(const std::string& args, Noise& noise);

    ////////////////////////////////////////////////////////////
    /// @brief Clones the configured circuit and its owned execution components.
    ///
    /// @return Independent circuit copy.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<CircuitBase> Clone() const override;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Resolves logical SPAM flags for BellPair construction and metadata queries.
    ///
    /// Uses the template sites documented by BellPair::HasSPAMErrors. Each flag is
    /// OR-reduced over both wires to match the encoding's circuit-wide SPAM policy.
    ///
    /// @param args Valid inner arguments returned by BellPair::NormalizeArgumentFormat.
    /// @param noise Noise model supplying logical localization predicates.
    /// @return Pair {noisy preparation, noisy readout}; flags describe localization,
    ///         not whether the current physical noise strength is nonzero.
    ////////////////////////////////////////////////////////////
    static std::pair<bool, bool> GetBoundaryNoise(const std::string& args, const Noise& noise);
};

#endif  // BELL_PAIR_HPP
