////////////////////////////////////////////////////////////
/// @file Encoding.hpp
/// @brief Dynamic interface for quantum error correction codes and error mitigation protocols.
///
/// This file contains the definition of the Encoding class, which provides a dynamic interface
/// for managing quantum error correction codes and error mitigation protocols in FaultSim.
/// The class acts as a factory that dynamically selects and instantiates specific encoding
/// implementations including surface codes, Steane codes, and error mitigation schemes,
/// providing unified access to encoding functionality across different quantum error correction approaches.
///
/// Author: Mark Myers II with the aid of Cursor
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef ENCODING_HPP
#define ENCODING_HPP

#include <array>
#include <filesystem>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "EncodingBase.hpp"
#include "None.hpp"
#include "RotatedSurfaceCode.hpp"
#include "SteaneCode.hpp"
#include "CliNR.hpp"
///**************************************************///
/// ^^^Include additional encoding scheme files here ///
///**************************************************///

////////////////////////////////////////////////////////////
/// @brief Encoding submodule names accepted by dynamic encoding construction.
////////////////////////////////////////////////////////////
inline const std::array<std::string, 4> ENCODING_SUBMODULES = {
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
    /// @brief Constructs an Encoding object with the specified encoding scheme.
    ///
    /// This constructor initializes the Encoding object based on the provided
    /// encoding scheme identifier.
    ///
    /// @param encodingScheme The encoding scheme to be used (e.g., "RotatedSurfaceCode(3)").
    /// @param simulatorIdentifier Quantum simulator backend (@c StabilizerState, @c StateVector, @c DensityMatrix).
    /// @throws std::invalid_argument if the encoding scheme is not implemented.
    ////////////////////////////////////////////////////////////
    Encoding(
        const std::string& encodingScheme,
        const std::string& simulatorIdentifier = "StabilizerState");

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Constructs a unique identifier string for a given encoding configuration.
    ///
    /// Converts an encoding name or configuration into a standardized identifier string used for
    /// file naming, directory structure, and plotting. The returned identifier is unique for each
    /// encoding and consistent across the simulation pipeline.
    ///
    /// @param encodingScheme Name or configuration of the encoding scheme.
    /// @param filesystemSafe Whether to sanitize the identifier for path usage.
    /// @return Canonical encoding identifier.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::string ConstructEncodingIdentifier(
        const std::string& encodingScheme,
        bool filesystemSafe = false);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Expands a possibly composite encoding configuration into per-simulation scheme strings.
    ///
    /// For circuit-dependent schemes such as CliNR, expansion uses the concrete logical circuit and
    /// configured physical-metric range to produce reusable concrete encoding identifiers.
    ///
    /// @param encodingScheme Top-level user encoding configuration (including type and parentheses).
    /// @param circuitConfig Concrete circuit configuration used by this simulation.
    /// @param noiseRange Minimum and maximum physical-metric values and configured resolution.
    /// @return A vector of full encoding strings, one for each `Simulation` / concrete `Encoding` run.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::string> GetComponentEncodingSchemes(
        const std::string& encodingScheme,
        const std::string& circuitConfig,
        const std::tuple<double, double, std::size_t>& noiseRange);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Whether the encoding scheme rejects sampled fault configurations (e.g. CliNR).
    ///
    /// @param encodingScheme Full encoding configuration string.
    /// @return True when rejection statistics must be tracked for conditional estimators.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static bool CheckRejectionSupport(
        const std::string& encodingScheme);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Combines per-component result matrices (from several child encodings) into one matrix.
    ///
    /// Used when a parent configuration maps to several runs that must be fused for collation or
    /// visualization. The exact combination rule (uniform average, custom weights, etc.) is
    /// determined by the specific encoding implementation; the default path applies uniform
    /// averaging of identically shaped numeric tables. When uncertainty columns are supplied as
    /// {variance, lower CI, upper CI}, variance is propagated with squared component weights and
    /// CI columns are reconstructed from the aggregate variance. See `UniformAverageKeyedDataVectors`
    /// in `Utility.hpp` and the per-type `AggregateData` statics.
    ///
    /// @param parentEncodingScheme The parent (possibly composite) encoding string; used to select a policy.
    /// @param circuitConfig Concrete circuit whose component data is being aggregated.
    /// @param componentEncodingResults Map from each child encoding string to its data columns.
    /// @param uncertaintyColumns Tuple of {variance column, lower-CI column, upper-CI column};
    ///        use -1 for absent columns.
    /// @param confidenceLevel Confidence level used for CI/variance conversion.
    /// @return One combined matrix, same structure as a single child when shapes match.
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::vector<std::vector<double>> AggregateData(
        const std::string& parentEncodingScheme,
        const std::string& circuitConfig,
        const std::unordered_map<std::string, std::vector<std::vector<double>>>& componentEncodingResults,
        std::tuple<int, int, int> uncertaintyColumns = std::tuple<int, int, int>{-1, -1, -1},
        double confidenceLevel = 95.0);

    //////////////////////////////////////////////////////////////////////////////////////////////////
    /// @brief Extracts and formats sweep-factor information for encodings.
    ///
    /// Given a set of encoding schemes and a sweep-factor attribute (e.g., "Distance"),
    /// this function returns a formatted attribute label and a nested map describing
    /// the relationship between encoding types and their relevant subtypes/components.
    /// Used for organizing data and labeling plots in multi-factor visualizations.
    ///
    /// @param encodingSchemes List of encoding scheme identifiers (e.g., names or configs).
    /// @param encodingAttribute Encoding attribute to be swept (e.g., "Distance").
    /// @return Pair of (formatted attribute name, nested map of encoding info).
    //////////////////////////////////////////////////////////////////////////////////////////////////
    static std::pair<std::string, std::unordered_map<std::string, std::unordered_map<std::string, double>>> GetRelevantEncodingInfo(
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
    /// @return Reference to this Encoding object.
    ////////////////////////////////////////////////////////////
    Encoding& operator=(Encoding&&) noexcept = default;

    ////////////////////////////////////////////////////////////
    /// @brief Provides access to the underlying EncodingBase instance.
    ///
    /// This overload of `operator()` returns a reference to the
    /// contained EncodingBase object, allowing callers to invoke
    /// its methods via dot-syntax (e.g. `enc().SomeMethod()`).
    ///
    /// @return Reference to the underlying EncodingBase object.
    /// @throws std::runtime_error if the Encoding has not been initialized.
    ////////////////////////////////////////////////////////////
    EncodingBase& operator()();

    ////////////////////////////////////////////////////////////
    /// @brief Provides read-only access to the underlying EncodingBase instance.
    ///
    /// This const overload of `operator()` returns a const reference
    /// to the contained EncodingBase, for calling only `const`-qualified methods.
    ///
    /// @return Const reference to the underlying EncodingBase object.
    /// @throws std::runtime_error if the Encoding has not been initialized.
    ////////////////////////////////////////////////////////////
    const EncodingBase& operator()() const;

  private:
    ///////////////////////////////////////////
    /// Unique pointer to the encoding implementation.
    ///////////////////////////////////////////
    std::unique_ptr<EncodingBase> encodingBase;
};

#endif  // ENCODING_HPP
