////////////////////////////////////////////////////////////
/// @file DecoderFaultModel.hpp
/// @brief Fixed noise assumptions for MWPM calibration.
///
/// Supplies uniform operation priors and combines equivalent joint effects.
/// The simulated physical noise remains owned by Noise.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef DECODER_FAULT_MODEL_HPP
#define DECODER_FAULT_MODEL_HPP

#include <Simulation/Utility/Types.hpp>

#include <map>
#include <string>
#include <vector>

class Noise;

////////////////////////////////////////////////////////////
/// @enum DecoderFaultModelMode
/// @brief Decoder calibration and probability policy.
////////////////////////////////////////////////////////////
enum class DecoderFaultModelMode {
  ////////////////////////////////////////////////////////////
  /// @brief Use the configured physical channel decomposition.
  ////////////////////////////////////////////////////////////
  adaptive,

  ////////////////////////////////////////////////////////////
  /// @brief Uniform full stabilizer catalogue, represented by its exact reduction.
  ////////////////////////////////////////////////////////////
  uniformGeneral,

  ////////////////////////////////////////////////////////////
  /// @brief Uniform nonidentity Pauli catalogue.
  ////////////////////////////////////////////////////////////
  uniformPauli
};

////////////////////////////////////////////////////////////
/// @struct DecoderFaultCalibration
/// @brief Explicit policy and literal-operation outcomes for constructing a decoder.
////////////////////////////////////////////////////////////
struct DecoderFaultCalibration {
    ////////////////////////////////////////////////////////////
    /// @brief Fixed calibration policy; Adaptive uses the ordinary event API.
    ////////////////////////////////////////////////////////////
    DecoderFaultModelMode mode;

    ////////////////////////////////////////////////////////////
    /// @brief Complete conditional outcomes for every catalogue operation, including identity, at each site.
    ////////////////////////////////////////////////////////////
    std::vector<FaultEvent> events;

    ////////////////////////////////////////////////////////////
    /// @brief Select the full General catalogue as an equivalence-test oracle.
    ////////////////////////////////////////////////////////////
    bool fullCatalogue = false;
};

////////////////////////////////////////////////////////////
/// @brief Parses a bare or parameterized MWPM identifier and rejects unknown modes.
///
/// Bare @c MWPM and @c MWPM(Adaptive) both select the adaptive mode;
/// @c MWPM(UniformGeneral) and @c MWPM(UniformPauli) select the uniform modes.
///
/// @param identifier Decoder configuration.
/// @return Requested policy.
/// @throws std::invalid_argument If the identifier or mode is unsupported.
////////////////////////////////////////////////////////////
DecoderFaultModelMode ParseDecoderFaultModel(const std::string& identifier);

////////////////////////////////////////////////////////////
/// @brief Returns the canonical mode name used in identifiers and paths.
///
/// The adaptive mode is plain @c MWPM, so @c MWPM(Adaptive) never appears in
/// identifiers or paths; the uniform modes keep their argument.
///
/// @param mode Decoder policy.
/// @return MWPM or its parameterized uniform identifier.
/// @throws std::invalid_argument If the policy is unknown.
////////////////////////////////////////////////////////////
std::string DecoderFaultModelIdentifier(DecoderFaultModelMode mode);

////////////////////////////////////////////////////////////
/// @brief Returns normalized operation probabilities at the original mixture endpoint q=1.
///
/// Includes identity and every reset with its original weight. Full catalogue
/// enumeration is intended for deterministic equivalence tests.
///
/// @param mode Uniform decoder policy.
/// @param arity Local noise arity, one or two.
/// @param fullCatalogue Enumerate the unreduced General mixture.
/// @return Ordered operation probabilities, including identity.
/// @throws std::invalid_argument For Adaptive or an arity other than one or two.
////////////////////////////////////////////////////////////
std::map<std::string, double> DecoderUniformEndpoint(DecoderFaultModelMode mode, int arity, bool fullCatalogue = false);

////////////////////////////////////////////////////////////
/// @brief Resolves the original mixture parameter from local AVG or WRST infidelity.
///
/// @param mode Uniform decoder policy.
/// @param arity Local noise arity.
/// @param infidelity Configured local scalar infidelity.
/// @param metric Configured ChannelInfidelity(AVG) or ChannelInfidelity(WRST).
/// @return Mixture parameter in [0,1].
/// @throws std::invalid_argument For a nonfinite, negative or unreachable target,
/// unsupported metric, Adaptive policy or unsupported arity.
////////////////////////////////////////////////////////////
double DecoderUniformMixtureParameter(
    DecoderFaultModelMode mode,
    int arity,
    double infidelity,
    const std::string& metric);

////////////////////////////////////////////////////////////
/// @brief Combines catalogue branches by physical location and joint detector/logical parity.
///
/// Each output event has endpoint probabilities; its occurrence weight is q.
/// Identity retains its measured outcome distribution, including intrinsic readout
/// randomness. The remaining unfaulted mass is 1-q and produces no detector edges.
///
/// @param calibration Complete literal calibration and its policy.
/// @param noise Localized schedule supplying arities only.
/// @return Canonical per-location endpoint effect distributions.
/// @throws std::invalid_argument If operation support is incomplete or duplicated,
/// branch probabilities are invalid, or the policy/arity is unsupported.
////////////////////////////////////////////////////////////
std::vector<FaultEvent> CanonicalizeDecoderFaults(const DecoderFaultCalibration& calibration, const Noise& noise);

////////////////////////////////////////////////////////////
/// @brief Computes the fixed endpoint metric once per policy and arity.
///
/// @param mode Uniform policy.
/// @param arity Local noise arity.
/// @param worst Whether to minimize pure-state fidelity.
/// @return Infidelity at the original mixture endpoint q=1.
////////////////////////////////////////////////////////////
double ComputeUniformEndpointInfidelity(DecoderFaultModelMode mode, int arity, bool worst);

#endif
