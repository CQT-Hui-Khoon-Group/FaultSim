////////////////////////////////////////////////////////////
/// @file Encoding.hpp
/// @brief Dynamic interface for quantum error correction codes and error mitigation protocols.
///
/// This file defines the runtime encoding facade. It normalizes encoding identifiers,
/// owns the selected `EncodingBase` implementation, and delegates construction,
/// component expansion, aggregation, initialization, and execution to registered encodings.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef ENCODING_HPP
#define ENCODING_HPP

#include <Simulation/Numerics/FidelityFitting.hpp>

#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "CliNR.hpp"
#include "EncodingBase.hpp"
#include "FourTwoTwoCode.hpp"
#include "None.hpp"
#include "RepetitionCode.hpp"
#include "RotatedSurfaceCode.hpp"
#include "SteaneCode.hpp"

////////////////////////////////////////////////////////////
/// @brief Encoding submodule names accepted by dynamic encoding construction.
////////////////////////////////////////////////////////////
inline const std::array<std::string, 6> ENCODING_SUBMODULES = {
    "FourTwoTwoCode",
    "RepetitionCode",
    "RotatedSurfaceCode",
    "SteaneCode",
    "CliNR",
    "None",
};

////////////////////////////////////////////////////////////
/// @class Encoding
/// @brief Encapsulates different encoding schemes for quantum error correction simulation.
///
/// The Encoding class provides functionality to bind a concrete `EncodingBase` implementation
/// from an encoding scheme string. Callers invoke `EncodingBase::Initialize` on the concrete instance via
/// `operator()` (e.g. `encoding().Initialize(...)`), typically after circuit types have built consistent
/// logical layouts and chosen logical-noise flags (see `CircuitBase::Setup`).
/// It holds a unique pointer to an object derived from EncodingBase, representing the chosen encoding scheme.
////////////////////////////////////////////////////////////
class Encoding {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Gets the encoding's configured-estimator fidelity model and paired uncertainty.
    ///
    /// Dispatches concrete encoding identifiers before any constituent aggregation.
    ///
    /// @param encodingScheme Concrete encoding identifier.
    /// @param request Constituent estimator observations and structural fit metadata.
    /// @return Owned predictor and cross-k paired uncertainty draws.
    ////////////////////////////////////////////////////////////
    static FidelityPredictor GetFidelityPredictor(const std::string& encodingScheme, const FidelityFitRequest& request);

    ////////////////////////////////////////////////////////////
    /// @brief Whether the encoding's fidelity model is the bounded stretched model.
    ///
    /// Such encodings receive unclipped NIS stratum means and projected P(k) fit weights; those without
    /// rejection fit strata pooled across strengths. True for None, CliNR, RepetitionCode, SteaneCode and
    /// RotatedSurfaceCode.
    ///
    /// @param encodingScheme Concrete encoding identifier.
    /// @return True when GetFidelityPredictor dispatches to GetBoundedStretchedFidelityPredictor.
    ////////////////////////////////////////////////////////////
    static bool UsesBoundedStretchedModel(const std::string& encodingScheme);

    ////////////////////////////////////////////////////////////
    /// @brief Whether rejecting collation projects with the signed accepted mass E[w*1_A | K=k].
    ///
    /// True for CliNR. FourTwoTwo keeps the proposal law P(k)P(A|k), which predicts its logical
    /// fidelity better with its protected model.
    ///
    /// @param encodingScheme Concrete encoding identifier.
    /// @return True when collation uses the signed accepted-mass projection.
    ////////////////////////////////////////////////////////////
    static bool UsesSignedAcceptanceProjection(const std::string& encodingScheme);

    ////////////////////////////////////////////////////////////
    /// @brief Constructs an Encoding object with the specified encoding scheme.
    ///
    /// This constructor initializes the Encoding object based on the provided
    /// encoding scheme identifier.
    ///
    /// @param encodingScheme Registered encoding identifier and optional arguments.
    /// @param simulatorIdentifier Registered quantum-simulator backend identifier.
    /// @throws std::invalid_argument if the encoding scheme is not implemented.
    ////////////////////////////////////////////////////////////
    Encoding(const std::string& encodingScheme, const std::string& simulatorIdentifier = "StabilizerState");

    ////////////////////////////////////////////////////////////
    /// @brief Filters requested decoders against an encoding's registered capabilities.
    ///
    /// Normalizes names for lookup while retaining the original spelling, order and multiplicity.
    /// All registered MWPM modes use the encoding's MWPM family capability.
    /// Does not initialize the encoding or construct decoders.
    ///
    /// @param encoding Concrete encoding whose registered identifiers are checked.
    /// @param decoderNames Requested decoder names.
    /// @param warnUnsupported Whether to report removed names and empty selections, including in quiet mode.
    /// @return Supported entries in their original order.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> FilterSupportedDecoders(
        const EncodingBase& encoding,
        const std::vector<std::string>& decoderNames,
        bool warnUnsupported = false);

    ////////////////////////////////////////////////////////////
    /// @brief Normalizes a registered encoding identifier through its derived argument formatter.
    ///
    /// Converts an encoding name or configuration into a standardized identifier string used for
    /// file naming, directory structure, and plotting. Unknown encoding types are rejected.
    ///
    /// @param encodingScheme Name or configuration of the encoding scheme.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return Canonical encoding identifier.
    ////////////////////////////////////////////////////////////
    static std::string ConstructEncodingIdentifier(const std::string& encodingScheme, bool filesystemSafe = false);

    ////////////////////////////////////////////////////////////
    /// @brief Expands a possibly composite encoding configuration into per-simulation scheme strings.
    ///
    /// Registered encodings may expand a parent configuration using the concrete logical circuit and
    /// configured physical-metric range. Encodings without an expansion policy return one canonical
    /// component containing the requested encoding.
    ///
    /// @param encodingScheme Top-level user encoding configuration (including type and parentheses).
    /// @param circuitConfig Concrete circuit configuration used by this simulation.
    /// @param noiseRange Minimum and maximum physical-metric values and configured resolution.
    /// @return A vector of full encoding strings, one for each `Simulation` / concrete `Encoding` run.
    ////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentEncodingSchemes(
        const std::string& encodingScheme,
        const std::string& circuitConfig,
        const std::tuple<double, double, std::size_t>& noiseRange);

    ////////////////////////////////////////////////////////////
    /// @brief Whether the encoding scheme can reject sampled fault configurations.
    ///
    /// @param encodingScheme Full encoding configuration string.
    /// @return True when rejection statistics must be tracked for conditional estimators.
    ////////////////////////////////////////////////////////////
    static bool CheckRejectionSupport(const std::string& encodingScheme);

    ////////////////////////////////////////////////////////////
    /// @brief Fidelity the encoding's fault-count model approaches at large fault counts.
    ///
    /// Matches each GetFidelityPredictor(): 0 for circuit readouts (None, CliNR), whose outputs decay to
    /// zero fidelity, and 1/2 for memories, whose fully randomized readout has fidelity 1/2.
    ///
    /// @param encodingScheme Encoding identifier.
    /// @return Large-fault fidelity L.
    ////////////////////////////////////////////////////////////
    static double GetLargeFaultFidelity(const std::string& encodingScheme);

    ////////////////////////////////////////////////////////////
    /// @brief Coherent onset constant lambda and its spread factor for an encoding and localization.
    ///
    /// Experiment::ModelData sets the onset scale kappa = lambda p / q^2, with q = E[K]/N at
    /// COHERENT_ONSET_REFERENCE_STRENGTH p.
    ///
    /// The localization is matched on its type and level only, so multipliers and SPAM are ignored:
    /// GateLevel(1|10) uses the GateLevel(1) constant.
    ///
    /// @param encodingScheme Encoding identifier.
    /// @param localizationIdentifier Localization identifier, such as GateLevel(0).
    /// @return lambda and spread for RepetitionCode, RotatedSurfaceCode and SteaneCode at GateLevel and
    ///         CircuitLevel levels 0 and 1; no value otherwise.
    ////////////////////////////////////////////////////////////
    static std::optional<std::pair<double, double>> GetCoherentOnsetConstant(
        const std::string& encodingScheme,
        const std::string& localizationIdentifier);

    ////////////////////////////////////////////////////////////
    /// @brief Fits the encoding-owned acceptance model for one concrete constituent.
    ///
    /// Non-rejecting encodings return one. The predictor is fitted during collation;
    /// its uncertainty is not included in logical-fidelity confidence intervals.
    /// CliNR uses its stretched-exponential model; FourTwoTwo uses shape-preserving
    /// PCHIP interpolation with a constant extension beyond its last observation.
    ///
    /// @param encodingScheme Concrete encoding identifier; overhead sweeps must be resolved first.
    /// @param circuitConfig Concrete constituent circuit identifier.
    /// @param successesByFaultCount Accepted proposal counts at sampled fault counts.
    /// @param trialsByFaultCount Corresponding total proposal counts.
    /// @return Acceptance probability as a function of fault count.
    ////////////////////////////////////////////////////////////
    static std::function<double(std::size_t)> GetAcceptancePredictor(
        const std::string& encodingScheme,
        const std::string& circuitConfig,
        const std::vector<std::pair<std::size_t, double>>& successesByFaultCount,
        const std::vector<std::pair<std::size_t, double>>& trialsByFaultCount);

    ////////////////////////////////////////////////////////////
    /// @brief Combines per-component result matrices (from several child encodings) into one matrix.
    ///
    /// Used when a parent configuration maps to several runs that must be fused for collation or
    /// visualization. Registered composite encodings provide their own combination policy. A single
    /// component without a registered policy is returned unchanged; zero or multiple components
    /// without a policy are rejected. Registered policies handle even single-component input.
    ///
    /// @param parentEncodingScheme The parent (possibly composite) encoding string; used to select a policy.
    /// @param circuitConfig Concrete circuit whose component data is being aggregated.
    /// @param componentEncodingResults Map from each child encoding string to its data columns.
    /// @param uncertaintyColumns Tuple of {variance column, lower-CI column, upper-CI column};
    ///        use -1 for absent columns.
    /// @param confidenceLevel Confidence level used for CI/variance conversion.
    /// @return One combined matrix, or the only component matrix unchanged.
    /// @throws std::invalid_argument If several components are supplied without a registered
    ///         aggregation policy.
    ////////////////////////////////////////////////////////////
    static std::vector<std::vector<double>> AggregateData(
        const std::string& parentEncodingScheme,
        const std::string& circuitConfig,
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentEncodingResults,
        std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
        double confidenceLevel = 95.0);

    ////////////////////////////////////////////////////////////
    /// @brief Extracts and formats sweep-factor information for encodings.
    ///
    /// This entry point is reserved for encoding sweep-factor extraction. The current
    /// implementation does not provide a registered extraction policy and therefore
    /// rejects every non-empty encoding list.
    ///
    /// @param encodingSchemes List of encoding scheme identifiers (e.g., names or configs).
    /// @param encodingAttribute Encoding attribute to be swept (e.g., "Distance").
    /// @return Pair of formatted attribute name and extracted encoding information when implemented.
    /// @throws std::invalid_argument For every currently registered encoding type.
    ////////////////////////////////////////////////////////////
    static SweepFactorInfo GetRelevantEncodingInfo(
        const std::vector<std::string>& encodingSchemes,
        const std::string& encodingAttribute);

    ////////////////////////////////////////////////////////////
    /// @brief Copy constructor.
    ///
    /// Initializes the Encoding object as a copy of another.
    ///
    /// @param other The Encoding object to copy from.
    ////////////////////////////////////////////////////////////
    Encoding(const Encoding& other);

    ////////////////////////////////////////////////////////////
    /// @brief Copy assignment operator.
    ///
    /// Copies another Encoding object into this one.
    ///
    /// @param other The Encoding object to copy from.
    /// @return Reference to this Encoding object.
    ////////////////////////////////////////////////////////////
    Encoding& operator=(const Encoding& other);

    ////////////////////////////////////////////////////////////
    /// @brief Move constructor (noexcept).
    ///
    /// Moves encoding implementation ownership into this wrapper.
    ///
    /// @param other Encoding wrapper whose implementation ownership is transferred.
    ////////////////////////////////////////////////////////////
    Encoding(Encoding&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Move assignment operator (noexcept).
    ///
    /// Moves encoding implementation ownership into this wrapper.
    ///
    /// @param other Encoding wrapper whose implementation is transferred.
    /// @return Reference to this Encoding object.
    ////////////////////////////////////////////////////////////
    Encoding& operator=(Encoding&& other) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Provides access to the underlying EncodingBase instance.
    ///
    /// This overload of `operator()` returns a reference to the
    /// contained EncodingBase object, allowing callers to invoke
    /// its methods via dot-syntax (e.g. `enc().SomeMethod()`).
    ///
    /// @return Reference to the underlying EncodingBase object.
    /// @throws std::runtime_error If implementation ownership is empty, such as after a move.
    ////////////////////////////////////////////////////////////
    EncodingBase& operator()();

    ////////////////////////////////////////////////////////////
    /// @brief Provides read-only access to the underlying EncodingBase instance.
    ///
    /// This const overload of `operator()` returns a const reference
    /// to the contained EncodingBase, for calling only `const`-qualified methods.
    ///
    /// @return Const reference to the underlying EncodingBase object.
    /// @throws std::runtime_error If implementation ownership is empty, such as after a move.
    ////////////////////////////////////////////////////////////
    const EncodingBase& operator()() const;

  private:
    ////////////////////////////////////////////////////////////
    /// Unique pointer to the encoding implementation.
    ////////////////////////////////////////////////////////////
    std::unique_ptr<EncodingBase> encodingBase;
};

#endif  // ENCODING_HPP
