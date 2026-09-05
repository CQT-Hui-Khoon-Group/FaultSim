////////////////////////////////////////////////////////////
/// @file DecoderBase.hpp
/// @brief Abstract interface for quantum error correction decoders.
////////////////////////////////////////////////////////////

#ifndef DECODERBASE_HPP
#define DECODERBASE_HPP

#include <Simulation/Utility/Utility.hpp>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

class Noise;

////////////////////////////////////////////////////////////
/// @class DecoderBase
/// @brief Minimal polymorphic interface for decoder implementations.
///
/// Concrete decoders translate detector defects into logical observable flips
/// and may refresh noise-dependent weights when the active channel changes.
////////////////////////////////////////////////////////////
class DecoderBase {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Default virtual destructor for polymorphic decoder cleanup.
    ////////////////////////////////////////////////////////////
    virtual ~DecoderBase() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Decodes observed defects into predicted logical observable flips.
    ///
    /// @param defects Detector identities observed for one trial.
    /// @return Logical qubit coordinates mapped to Pauli observables flipped by the correction.
    ////////////////////////////////////////////////////////////
    virtual std::unordered_map<QubitCoordinates, std::vector<char>> Decode(
        const std::vector<Detector>& defects) = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Creates a copy of the decoder.
    ///
    /// @return Heap-allocated decoder clone with equivalent decoding state.
    ////////////////////////////////////////////////////////////
    virtual std::unique_ptr<DecoderBase> Clone() const = 0;

    ////////////////////////////////////////////////////////////
    /// @brief Refreshes noise-dependent decoder weights.
    ///
    /// Stateless decoders may ignore this hook.  Graph decoders use it to update
    /// edge weights when the noise parameter changes without rebuilding topology.
    ///
    /// @param noise Active noise model/parameter lane.
    ////////////////////////////////////////////////////////////
    virtual void RefreshDecoderWeights(
        const Noise& noise);
};

////////////////////////////////////////////////////////////
/// @brief Builds a deterministic key for a circuit location.
///
/// @param circuitLocation Circuit location to serialize.
/// @return Canonical key suitable for cache maps.
////////////////////////////////////////////////////////////
std::string DecoderCircuitLocationKey(
    const CircuitLocation& circuitLocation);

////////////////////////////////////////////////////////////
/// @brief Builds a deterministic key for a fault operation at a location.
///
/// @param circuitLocation Circuit location where the operation is inserted.
/// @param operationLabel Non-identity operation label.
/// @return Canonical key suitable for cache maps.
////////////////////////////////////////////////////////////
std::string DecoderFaultEventKey(
    const CircuitLocation& circuitLocation,
    const std::string& operationLabel);

////////////////////////////////////////////////////////////
/// @brief Returns the fault-channel arity represented by a localized site.
///
/// @param noise Noise model whose two-qubit-channel setting is active.
/// @param circuitLocation Localized circuit operation.
/// @return Channel arity used for sampling-distribution lookup.
////////////////////////////////////////////////////////////
int DecoderFaultChannelArity(
    const Noise& noise,
    const CircuitLocation& circuitLocation);

////////////////////////////////////////////////////////////
/// @brief Identifies artificial one-detector boundary support outcomes.
///
/// @param outcome Fault outcome to inspect.
/// @return True for positive probability at most 1e-12, one detector, and no observables.
///         This is a structural classification, not a check of the outcome's provenance.
////////////////////////////////////////////////////////////
bool DecoderIsSyntheticBoundaryOutcome(
    const FaultOutcome& outcome);

#endif  // DECODERBASE_HPP
