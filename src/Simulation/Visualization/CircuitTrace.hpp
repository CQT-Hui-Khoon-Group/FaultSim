////////////////////////////////////////////////////////////
/// @file CircuitTrace.hpp
/// @brief Circuit descriptions, seeded execution records, and deferred visualization APIs.
////////////////////////////////////////////////////////////

#pragma once

#include <Simulation/Decoding/DecoderBase.hpp>
#include <Simulation/Simulator/SimulatorBase.hpp>

#include <filesystem>

#include "CircuitVisualization.hpp"

////////////////////////////////////////////////////////////
/// @struct CircuitTopologyRegion
/// @brief One ordered stabilizer face and its reusable ancilla register in a schematic topology.
////////////////////////////////////////////////////////////
struct CircuitTopologyRegion {
    ////////////////////////////////////////////////////////////
    /// @brief Data-qubit polygon vertices in perimeter order.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> boundary;
    ////////////////////////////////////////////////////////////
    /// @brief Ancilla identities reused to measure this face; relocation is display-only.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> ancillas;
    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer basis ('X' or 'Z') for fixed plaquettes; zero retains schematic face styling.
    /// Weight-two boundaries form a semicircle toward their check ancilla.
    ////////////////////////////////////////////////////////////
    char pauliType = 0;
};

////////////////////////////////////////////////////////////
/// @struct CircuitDiagramDescription
/// @brief Static register, ideal preparation, and schematic geometry for one circuit context.
/// Layouts are owned by this description so rendering does not depend on an encoding lifetime.
////////////////////////////////////////////////////////////
struct CircuitDiagramDescription {
    ////////////////////////////////////////////////////////////
    /// @brief Concrete initialization/observable identifier.
    ////////////////////////////////////////////////////////////
    std::string circuitConfig;
    ////////////////////////////////////////////////////////////
    /// @brief Concrete encoding identifier, including its parameters.
    ////////////////////////////////////////////////////////////
    std::string encodingIdentifier;
    ////////////////////////////////////////////////////////////
    /// @brief All registered physical wires, including untouched wires.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> wires;
    ////////////////////////////////////////////////////////////
    /// @brief Ideal preparation definition without measurement outcomes.
    ////////////////////////////////////////////////////////////
    CircuitLayout preparation;
    ////////////////////////////////////////////////////////////
    /// @brief Ideal terminal readout definition used only by the conceptual diagram.
    ////////////////////////////////////////////////////////////
    CircuitLayout readout;
    ////////////////////////////////////////////////////////////
    /// @brief Placement-aware noise annotations on the original localized schedule.
    ////////////////////////////////////////////////////////////
    std::vector<ConceptualNoiseSite> noiseSites;
    ////////////////////////////////////////////////////////////
    /// @brief Original noisy cycles mapped to displayed cycles after symbolic/ideal insertions.
    ////////////////////////////////////////////////////////////
    std::map<std::uint64_t, std::uint64_t> noisyCyclePositions;
    ////////////////////////////////////////////////////////////
    /// @brief Physical data wires subject to the conceptual classical recovery step.
    ////////////////////////////////////////////////////////////
    std::vector<QubitCoordinates> recoveryWires;
    ////////////////////////////////////////////////////////////
    /// @brief Noisy protocol batches for the conceptual view.
    ////////////////////////////////////////////////////////////
    std::vector<std::vector<CircuitLayout>> batches;
    ////////////////////////////////////////////////////////////
    /// @brief Optional schematic physical positions keyed by physical coordinate.
    ////////////////////////////////////////////////////////////
    std::map<QubitCoordinates, std::pair<double, double>> positions;
    ////////////////////////////////////////////////////////////
    /// @brief Stabilizer faces; recorded couplings place reused ancillas inside the active face.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitTopologyRegion> topologyRegions;
    ////////////////////////////////////////////////////////////
    /// @brief Whether preparation is restored from the initialized encoding cache.
    ////////////////////////////////////////////////////////////
    bool cachedPreparation = false;
    ////////////////////////////////////////////////////////////
    /// @brief Optional encoding-supplied conceptual sequence, including ideal symbolic operations.
    ////////////////////////////////////////////////////////////
    std::vector<SimulatorBase::ExecutionOperation> conceptualOperations;
    ////////////////////////////////////////////////////////////
    /// @brief Classical conditions at conceptual cycle boundaries; these are not quantum gates.
    ////////////////////////////////////////////////////////////
    std::map<std::uint64_t, std::string> conceptualConditions;
};

////////////////////////////////////////////////////////////
/// @struct CircuitControlConnection
/// @brief A classical measurement dependency of an ideal Pauli correction.
////////////////////////////////////////////////////////////
struct CircuitControlConnection {
    ////////////////////////////////////////////////////////////
    /// @brief Index in the execution record's measurement list.
    ////////////////////////////////////////////////////////////
    std::size_t measurement = 0;
    ////////////////////////////////////////////////////////////
    /// @brief Execution cycle containing the controlled correction.
    ////////////////////////////////////////////////////////////
    std::uint64_t cycle = 0;
    ////////////////////////////////////////////////////////////
    /// @brief Physical targets and Pauli letters selected by this measurement.
    ////////////////////////////////////////////////////////////
    PauliOperator correction;
};

////////////////////////////////////////////////////////////
/// @struct CircuitExecutionTrace
/// @brief Operations, measurements, and decoder results from one seeded execution attempt.
/// A saved trial's seed and setup reproduce its attempt; manual diagnostics may use a fresh seed.
////////////////////////////////////////////////////////////
struct CircuitExecutionTrace {
    ////////////////////////////////////////////////////////////
    /// @brief Concrete component identifier whose initialization is executed.
    ////////////////////////////////////////////////////////////
    std::string circuitConfig;
    ////////////////////////////////////////////////////////////
    /// @brief Fixed sampled faults; empty for direct-channel execution.
    ////////////////////////////////////////////////////////////
    SampledFaultConfiguration faults;
    ////////////////////////////////////////////////////////////
    /// @brief Gates, faults, and measurement outcomes in execution order.
    ////////////////////////////////////////////////////////////
    SimulatorBase::ExecutionRecord execution;
    ////////////////////////////////////////////////////////////
    /// @brief Exact classical dependencies of executed ideal corrections.
    ////////////////////////////////////////////////////////////
    std::vector<CircuitControlConnection> controls;
    ////////////////////////////////////////////////////////////
    /// @brief Resolved measurement seed; absent for structural descriptions.
    ////////////////////////////////////////////////////////////
    std::optional<std::uint64_t> seed;
    ////////////////////////////////////////////////////////////
    /// @brief Whether this attempt passed the encoding's actual acceptance checks.
    ////////////////////////////////////////////////////////////
    bool accepted = false;
    ////////////////////////////////////////////////////////////
    /// @brief Whether this record is structural rather than a sampled execution.
    ////////////////////////////////////////////////////////////
    bool conceptual = false;
    ////////////////////////////////////////////////////////////
    /// @brief Results average accepted histories; the pictured execution remains one seeded history.
    ////////////////////////////////////////////////////////////
    bool configurationAveraged = false;
    ////////////////////////////////////////////////////////////
    /// @brief Independent acceptance equations; exact acceptance probability is 2^-rank.
    /// Present for accepted traces evaluated with symbolic stabilizer analysis.
    ////////////////////////////////////////////////////////////
    std::optional<std::size_t> acceptanceRank;
    ////////////////////////////////////////////////////////////
    /// @brief Logical contributions; configurationAveraged distinguishes conditional averages.
    ////////////////////////////////////////////////////////////
    std::map<std::string, double> expectations;
    ////////////////////////////////////////////////////////////
    /// @brief Observed detectors and decoder-specific recovery/path diagnostics.
    ////////////////////////////////////////////////////////////
    std::map<std::string, DecoderDiagnostic> decoders;
    ////////////////////////////////////////////////////////////
    /// @brief Diagnostic protocol notes, including rejection and analytical recovery.
    ////////////////////////////////////////////////////////////
    std::vector<std::string> notes;
};

////////////////////////////////////////////////////////////
/// @brief Returns a canonical key for visible operations, measurements, and recovery outcomes.
/// Probabilities retain six significant digits independently of display rounding; seeds are excluded.
////////////////////////////////////////////////////////////
std::string CircuitTrajectoryKey(const CircuitExecutionTrace& trace);

////////////////////////////////////////////////////////////
/// @brief Renders decoder-specific diagnostics without rerunning a simulation.
/// CSS graph families are exported separately. Native syndrome histories and analytical
/// recovery marginals are shown without inventing matching edges or executed corrections.
/// Only decoders present in the result are shown when result metadata is available.
/// Empty diagnostics (including None and CLINR traces) produce no decoding artifacts.
///
/// @param description Encoding geometry and code identifier.
/// @param trace Recorded detector outcomes and backend recovery decisions.
/// @param directory Destination for images, plot sources, and diagnostic tables.
/// @param caption Provenance retained in renderer source comments.
/// @param extension Static image format supported by GNUplot.
/// @param darkMode Whether to use black backgrounds and light neutral foregrounds.
////////////////////////////////////////////////////////////
void RenderDecoderDiagnostics(const CircuitDiagramDescription& description,
    const CircuitExecutionTrace& trace, const std::filesystem::path& directory,
    const std::string& caption, const std::string& extension = "png", bool darkMode = false);

////////////////////////////////////////////////////////////
/// @brief Draws one check family as separated, vertically stacked detector-event layers.
///
/// Defects are red and corrections green; neutral nodes follow the theme.
/// Native links show check adjacency/history, not matching decisions.
/// Steane checks share a layer per syndrome round; matching boundary stubs are not
/// physical code boundaries. Calibrated single-fault lifts are identified in the heading.
///
/// @param description Encoding-provided physical geometry.
/// @param diagnostic One already-separated check family, with recorded detector events.
/// @param prefix Output filename prefix (without an extension).
/// @param title Descriptive heading identifying the encoding and check family.
/// @param extension GNUplot static output format.
/// @param darkMode Whether to use a black background and light neutral nodes.
/// @param includeAllEdges Whether to also show unselected cross-time and fallback boundary edges.
////////////////////////////////////////////////////////////
void RenderDetectorLayers(const CircuitDiagramDescription& description,
    const DecoderDiagnostic& diagnostic, const std::filesystem::path& prefix,
    const std::string& title, const std::string& extension = "png", bool darkMode = false,
    bool includeAllEdges = false);

////////////////////////////////////////////////////////////
/// @brief Renders a recorded attempt without rerunning or modifying simulation data.
///
/// Writes circuit TeX/PDF, available topology images/animations, and decoder views with TSV tables.
/// Topology animations use 1 fps; FFmpeg enables MP4 and antialiased GIF output.
/// Source labels and optional occurrence counts are retained in renderer-source comments.
///
/// @param description Static circuit structure and optional geometry.
/// @param trace Recorded operations, measurements, and classical decisions.
/// @param directory Destination for renderer sources, logs, and generated diagrams.
/// @param occurrences Optional diagnostic frequency numerator; saved-trial replay passes one.
/// @param repetitions Optional diagnostic frequency denominator; saved-trial replay passes one.
/// @param source Stored-source label, checked against acceptance by the replay sweep.
/// @param plotExtension Static topology/decoder format: png, pdf, or svg. Circuit output is always PDF.
/// @param darkMode Whether to use a dark theme across all generated views.
/// @throws std::runtime_error If writing or an external renderer fails.
////////////////////////////////////////////////////////////
void RenderCircuitTrace(const CircuitDiagramDescription& description, const CircuitExecutionTrace& trace, const std::filesystem::path& directory, std::size_t occurrences, std::size_t repetitions, const std::string& source, const std::string& plotExtension = "png", bool darkMode = false);
////////////////////////////////////////////////////////////
/// @brief Exports a structural wire diagram with symbolic conditions and no invented outcomes.
///
/// @param description Encoding-provided circuit, ideal setup, and noise locations.
/// @param directory Destination for circuit TeX, PDF, and compilation log.
/// @param darkMode Whether to use a dark page and light neutral elements.
////////////////////////////////////////////////////////////
void RenderConceptualCircuit(const CircuitDiagramDescription& description, const std::filesystem::path& directory, bool darkMode = false);

class Configurator;
////////////////////////////////////////////////////////////
/// @brief Selects saved attempts uniformly and replays each once on its original backend.
///
/// Limits apply separately to accepted/rejected sources in each strength and stratum.
/// Restores ReplaySetup and verifies acceptance and accepted contributions before rendering.
/// Existing trial data and rejection-coverage partitions are read without modification.
///
/// @param cfg Concrete/composite contexts, ranges, and source/output roots.
/// @param limit Maximum records per source, strength, and stratum; direct backends have one
/// group per strength. Defaults to 10; zero disables rendering.
/// @throws std::runtime_error If no records match or any context fails to execute or render.
////////////////////////////////////////////////////////////
void VisualizeCircuitDiagrams(const Configurator& cfg, std::size_t limit = 10);
