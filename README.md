# FaultSim: A Modular Quantum Simulation Framework

[![C++ Standard](https://img.shields.io/badge/C%2B%2B-23-blue)](https://isocpp.org/std/the-standard)

FaultSim is a modular framework for simulating arbitrary Clifford circuits under noise, with specialized support for quantum error-correction and error-mitigation protocols. It provides a flexible architecture for composing circuits, encodings, noise models, and decoding algorithms with high performance and extensibility.

## 🎯 Overview

FaultSim enables researchers to:
- **Simulate diverse QEC codes** including surface codes, stabilizer codes, and custom encodings
- **Model realistic noise** with customizable quantum channels and localization strategies
- **Compare decoding algorithms** including MWPM and custom decoders
- **Analyze fault tolerance** through statistical analysis and visualization
- **Extend functionality** through a well-designed modular architecture

## 🏗️ Architecture & Design Philosophy

### Modular Component Architecture

FaultSim is built around a **component-based architecture** where each major subsystem is designed as an independent, pluggable module. This design enables:

- **Easy extension** of new quantum codes, noise models, and decoders
- **Independent development** and testing of components
- **Runtime configuration** of simulation parameters
- **High performance** through optimized, specialized implementations

### Core Design Principles

1. **Separation of Concerns**: Each component has a single, well-defined responsibility
2. **Interface-Based Design**: Components communicate through abstract interfaces
3. **Factory Pattern**: Dynamic instantiation of components based on configuration
4. **Strategy Pattern**: Pluggable algorithms for different simulation strategies
5. **Direct Progress Reporting**: Experiment orchestration updates the logging and progress subsystems as work completes

## 📁 Project Structure

```
FaultSim/
├── src/                          # Source code
│   ├── Main.cpp                  # Entry point
│   └── Simulation/               # Core simulation engine
│       ├── Circuit/              # Quantum circuit implementations
│       │   ├── CircuitBase.hpp   # Abstract circuit interface
│       │   ├── Memory.hpp        # Memory state preparation
│       │   ├── Random.hpp        # Random Clifford circuits
│       │   ├── CliffordUnitaryCircuitGeneration.hpp  # Native Clifford generation helpers
│       │   └── CircuitFile.hpp   # File-backed circuit layouts
│       ├── Encoding/             # Error-correction and mitigation encodings
│       │   ├── EncodingBase.hpp  # Abstract encoding interface
│       │   ├── ErrorCorrectionCodeBase.hpp
│       │   ├── CliNR.hpp
│       │   ├── RotatedSurfaceCode.hpp
│       │   ├── SteaneCode.hpp    # Steane code implementation
│       │   └── None.hpp          # No encoding (logical=physical)
│       ├── Noise/                # Noise modeling system
│       │   ├── Channel/          # Quantum channels
│       │   │   ├── ChannelBase.hpp
│       │   │   ├── Depolarizing.hpp
│       │   │   ├── AmplitudeDamping.hpp
│       │   │   ├── PauliTwirling.hpp
│       │   │   ├── Nonunitary.hpp
│       │   │   └── Unitary.hpp
│       │   └── Localization/     # Noise localization strategies
│       │       ├── LocalizationBase.hpp
│       │       ├── CircuitLevel.hpp
│       │       ├── CodeCapacity.hpp
│       │       ├── GateLevel.hpp
│       │       ├── LocalizationFile.hpp
│       │       └── Phenomenological.hpp
│       ├── Decoding/             # Error correction decoders
│       │   ├── DecoderBase.hpp   # Abstract decoder interface
│       │   └── MWPM.hpp          # Minimum Weight Perfect Matching
│       ├── Simulator/            # Quantum state simulators
│       │   ├── SimulatorBase.hpp
│       │   ├── StateVector.hpp
│       │   ├── DensityMatrix.hpp
│       │   ├── StabilizerState.hpp
│       │   └── PauliFrame.hpp    # Internal Pauli-frame helper
│       ├── Experiment/           # Experiment orchestration
│       ├── Collation/            # Data aggregation and analysis
│       ├── Visualization/        # Plotting and visualization
│       ├── Configurator/         # Configuration management
│       ├── Logging/              # Logging and progress tracking
│       ├── Progress/             # Progress reporting
│       ├── Numerics/             # Statistical and numerical utilities
│       └── Utility/              # Common utilities and types
├── cmake/                        # CMake support files
├── Configs/                      # Configuration files
├── Resources/                    # Circuit and noise model resources
├── Data/                         # Simulation output data
├── Results/                      # Analysis and visualization results
├── tests/                        # Unit and performance tests
└── docs/                         # Generated documentation
```

## 🔧 Core Components

### 1. Circuit System (`src/Simulation/Circuit/`)

The circuit system provides a flexible framework for defining quantum circuits:

- **`CircuitBase`**: Abstract interface for all circuit types
- **`Memory`**: State preparation and memory experiments
- **`Random`**: Random Clifford circuit generation
- **`CircuitFile`**: File-backed circuit layout loading

**Extensibility**: Add new circuit types by inheriting from `CircuitBase` and implementing the required interface.

### 2. Encoding System (`src/Simulation/Encoding/`)

The encoding system implements quantum error correction and mitigation schemes:

- **`EncodingBase`**: Abstract interface for all encoding schemes
- **`ErrorCorrectionCodeBase`**: Shared base for QEC code implementations
- **`CliNR`**: CliNR error-mitigation protocol
- **`RotatedSurfaceCode`**: Rotated surface code with configurable distances
- **`SteaneCode`**: 7-qubit Steane code implementation
- **`None`**: Identity encoding (no error correction)

**Extensibility**: Implement a new scheme by inheriting from `EncodingBase` and implementing its pure virtual circuit/state encoding and cloning interface. Error-correction-specific subclasses may additionally provide syndrome extraction, fault outcomes, and decoder support; mitigation and identity schemes need not do so.

CliNR parent identifiers use `CliNR(overhead)` or `CliNR(overhead|a:b)`. Before simulation, each parent is resolved into reusable concrete `CliNR(t|i)` components, where `t` is the subcircuit count and `i` identifies a selected stabilizer set. CliNR reports correction through the `Native` decoder identifier and may retain rejected fault configurations for rejection-sampling statistics.

### 3. Noise System (`src/Simulation/Noise/`)

The noise system models quantum noise with two components:

#### Channels (`src/Simulation/Noise/Channel/`)
- **`ChannelBase`**: Abstract quantum channel interface
- **`Depolarizing`**: Pauli noise with configurable ratios
- **`AmplitudeDamping`**: Energy relaxation noise
- **`Nonunitary`** and **`NonunitaryWithFixedRatios`**: General nonunitary channel models
- **`Unitary`**: Unitary error channels
- **`NonunitaryWithUnitaryKraus`**: Persisted random-unitary mixtures with configurable branch probabilities
- **`NonunitaryWithDilutedUnitaryKraus`**: Fixed-angle random-unitary errors diluted by an identity branch
- **`StochasticStabilizer`**: Persisted nonnegative stabilizer-channel mixtures with exact sampling distributions
- **`Mixture`**: Recursively weighted convex mixtures of registered channels
- **`PauliTwirling`**: Pauli-twirled channel approximations

#### Localization (`src/Simulation/Noise/Localization/`)
- **`LocalizationBase`**: Abstract noise localization interface
- **`CircuitLevel`**: Realistic circuit-level noise
- **`CodeCapacity`**: First-cycle noise in each encoded segment, excluding qubits measured in that segment
- **`GateLevel`**: Gate-localized noise models
- **`LocalizationFile`**: File-backed localization data
- **`Phenomenological`**: Currently retains encoded noise only at absolute circuit cycle zero

**Extensibility**: Add new noise models by:
1. Inheriting from `ChannelBase` for new quantum channels
2. Inheriting from `LocalizationBase` for new noise localization strategies

### 4. Decoding System (`src/Simulation/Decoding/`)

The decoding system implements error correction algorithms:

- **`DecoderBase`**: Abstract decoder interface
- **`MWPM`**: Minimum Weight Perfect Matching backed by PyMatching/libstim

Matching-model priors retain the configured operation labels and their conditional measurement branches. Decoder construction does not automatically Pauli-twirl a channel. MWPM uses singleton fault models, which do not, by themselves, reproduce every multi-fault Clifford interaction.

Steane MWPM uses correlated graph decompositions for faults affecting more than two
checks. For non-graphlike models, an unambiguous original single-fault syndrome supplies
its calibrated logical parity before projected matching is used for other syndromes.
This single-fault consistency step is not native recovery or an exact maximum-likelihood decoder.
Its predictions refer to logical readout parity, independently of native Steane recovery.
Calibration uses the same preparation and readout context as execution, including noisy preparation.
Native sampled code-capacity readout applies physical corrections before residual Hamming recovery;
ideal native observables use terminal CSS recovery. Surface fidelity uses explicit
preparation axes and a physically encoded ideal inverse, omitting inverse identity gates.

Encodings that assemble complementary ideal-memory probes join them by physical fault and complete detector pattern, not by probe-local branch numbers. Inconsistent or ambiguous probe distributions are rejected. Cached matching columns are checked against the current assembled outcomes before reuse; stale topology is rebuilt from those outcomes.

**Extensibility**: Implement new decoders by inheriting from `DecoderBase` and providing:
- Decoder graph construction
- Syndrome decoding logic
- Error correction output

### 5. Simulator System (`src/Simulation/Simulator/`)

The simulator system provides three selectable quantum state representations:

- **`SimulatorBase`**: Shared simulator interface
- **`StateVector`**: Dense pure-state simulation for unitary noise channels; nonunitary combinations are skipped and reported
- **`DensityMatrix`**: Dense mixed-state simulation supporting general Kraus channels
- **`StabilizerState`**: Efficient stabilizer simulation suitable for larger Clifford circuits
- **`PauliFrame`**: Internal Pauli-frame tracking helper; it is not a `Simulators` configuration identifier
- All backends implement the shared supported Clifford-gate and measurement interface

Simulators accept readable circuit layouts and reusable prepared circuits. Encodings
retain prepared instructions across trials to reduce repeated gate and target preparation.

In the low-level simulator API, batched gate and reset targets are ordered occurrences.
Repeated targets and overlapping pairs execute sequentially; disjoint batches retain
their fast path. Two-qubit occurrences require distinct targets and complete pairs.
Configured circuit cycles require disjoint targets, checked during file loading and
noise localization.
Operation tokens within each cycle and emitted idle-noise locations have stable
ordering, preserving fault-location identities and seeded gate traversal after reload.

## 🚀 Getting Started

### Prerequisites

- **C++23** compatible compiler (GCC 14+ or Clang 16+)
- **CMake** 4.1 or higher
- **Eigen3** (linear algebra)
- **TBB** (parallel runtime)
- **pkg-config** (native package discovery)
- **GLPK** (linear programming)
- **COIN-OR CLP** and **CoinUtils** (linear optimization)
- **NLopt** (nonlinear optimization)
- **libzstd** (compressed experiment data)
- **libpng** and **Pango** development libraries for lossless PNG frame composition
  and the private GNUplot renderer (pkg-config modules `libpng` and `pangocairo`)
- **Cairo** and **Poppler GLib** development libraries for native vector-PDF composition
  (pkg-config modules `cairo-pdf` and `poppler-glib`)

CMake fetches the remaining C++ dependencies, including argparse, inipp, nlohmann-json, ALGLIB, SCS, SCIP, QuEST, PyMatching/libstim and GoogleTest.

CMake builds a private GNUplot renderer in `build/renderer/`. It preserves Cairo drawing and uses
faster lossless PNG compression (larger files, identical pixels). Both plot and circuit
exports use this renderer; system GNUplot and its libraries are left untouched.

Required rendering and documentation tools:

- **Doxygen** for generated API documentation
- **Graphviz** (`dot`) for Doxygen diagrams
- **LaTeX** (`xelatex`) and **makeindex** to compile the generated API manual into PDF; `pdflatex` is used for circuit diagrams
- **FFmpeg** for seekable topology videos and antialiased animation frames

### Installation

```bash
# Enter an existing FaultSim checkout
cd FaultSim

# Build the project
cmake -S . -B build
cmake --build build -j

# Generate documentation (optional)
cmake --build build --target docs
```

The `docs` target generates HTML and LaTeX sources. It does not compile the PDF
manual; that is a separate `make -C docs/latex` step when the LaTeX tools are installed.

### Testing

Build and run the tests:

```bash
cmake --build build --target tests -j
ctest --test-dir build --output-on-failure
```

To run the test binary directly, use the build directory as the working directory:

```bash
(cd build && ./FaultSimTests)
```

The optional composition comparison covers one- and two-qubit channel sequences,
independent strengths, decomposition cost, L1 overhead, observable variance, and
neighboring-strength sample reuse:

```bash
(cd build && FAULTSIM_COMPOSITION_BENCHMARK=1 ./FaultSimTests --gtest_filter='ChannelComposition.*')
```

It writes `build/Testing/Results/channel-composition.csv`. The comparison measures
decomposition overhead, not an end-to-end time-to-precision guarantee.

### Basic Usage

```bash
# Run with default configuration
./FaultSim

# Run with custom configuration
./FaultSim Configs/MyConfig.ini

# Run specific simulation stages
./FaultSim --simulate --collate --visualize
```

### Configuration

FaultSim uses INI-style configuration files. Key sections:

```ini
[CodeInit]

# Logical circuit/state to test; Memory(AVG) averages the six Pauli eigenstates.
CircuitLayouts = Memory(+Z)

# Report logical infidelity against worst-case physical channel infidelity.
LogicalMetric = Infidelity
PhysicalMetric = ChannelInfidelity(WRST)

# Compare code distances 3 and 5 on the selected circuit.
Encodings = RotatedSurfaceCode(3), RotatedSurfaceCode(5)

# Noise channel; omitting [...] uses the default CircuitLevel localization.
# Specify [...] to choose another localization, e.g. Depolarizing[GateLevel(1|10)].
Noises = Depolarizing

# Place noise after ordinary gates; Before is also supported.
NoisePlacement = After

# Decoder used to choose corrections.
Decoders = MWPM

# Simulation backend; StabilizerState supports stabilizer-channel decompositions.
Simulators = StabilizerState

[CodeSim]

# Allowed relative channel-decomposition error; 0 disables approximation.
DecompositionApproximationTolerance = 0

# Number of accepted trials requested per simulation batch.
BatchSize = 1000

# Precision threshold used to stop sampling; 0 skips precision checking.
ConvergenceThreshold = 0.1

# Physical-metric sweep bounds and number of evaluation points.
MinPhysicalMetric = 1e-9
MaxPhysicalMetric = 1e-1
Resolution = 73

# Reuse reference samples at other physical strengths via rejection sampling.
UseRejectionSampling = True

# Adaptively sample fault counts and model the intervening values.
InterpolateFaultCounts = True

# True requires MinFaultCount and MaxFaultCount, e.g. 1 and 50.
UseFaultCountRange = False

[DataProcessing]

# Two-sided confidence level in percent for uncertainty estimates.
ConfidenceLevel = 99

# Visible logical-metric limits; use a positive lower bound for log scale.
MinLogicalView = 1e-9
MaxLogicalView = 1.0

# Visible physical/swept-axis limits.
MinPhysicalView = 1e-9
MaxPhysicalView = 1e-1

# Logarithmic scales for the logical-metric and swept axes, respectively.
MetricAxisLogScale = True
SweptAxisLogScale = True

# False shows error bars; True shows shaded uncertainty bands.
DisplayShadedUncertainty = false

# Add a y=x reference line to channel-infidelity plots when True.
DisplayLinearReference = false

# Generate logical-metric plots against physical infidelity and fault count.
# Add CircuitDiagrams(N) to replay N accepted and N rejected saved trials per context, when available;
# bare CircuitDiagrams defaults to 10, and CircuitDiagrams(0) disables it.
SweepFactors = ChannelInfidelity, FaultCount

# Output image format; defaults to png when omitted.
PlotExtension = png

# Black backgrounds and light neutral text/lines; colored curves keep their colors.
# Omit this setting or use False for light figures.
DarkMode = False

# Physical-curve fitting: Hill or None; fault-count modeling is separate.
CurveFitting = Hill

# Statistical estimator: NIS (normalized importance sampling), IS, or RIS.
Estimator = NIS

# Enable sample collection, result collation, and plot generation independently.
Simulate = True
Collate = True
Visualize = True

# Storage roots for processed results, raw trial data, and logs.
ResultsDirectory = Results/
DataDirectory = Data/
LogsDirectory = Logs/

[General]

# Suppress logging with Quiet, or request detailed logging with Verbose.
Quiet = False
Verbose = False

# Enable supported encoding/decoding simulation shortcuts.
QuickSimulation = True

# Enable parallel trial execution. Collation and visualization always use parallel execution.
Parallel = True

# True clears regenerable derived caches before running.
ClearCache = False

# Destructive clearing targets (e.g. Random or CliNR); empty preserves data.
ClearData =
```

`NoisePlacement` accepts `Before` or `After` and defaults to `After` when omitted.
It controls noise around ordinary operations. At locations selected as noisy, reset
noise follows the ideal reset and measurement noise precedes the ideal measurement.
`GateLevel(...|SPAM)` includes encoded resets and measurements but excludes logical
benchmark preparation/readout queries; without `SPAM`, GateLevel excludes both.

Noise JSON files can attach several channels to the same gate type. Give each rule
a distinct unsigned 32-bit integer `sequence`; lower values run first, independently of JSON order:

```json
{
  "useTwoQubitChannels": true,
  "relativePhysicalMetricValues": true,
  "logicalNoise": {"gates": "ALL", "initialization": false, "measurement": false},
  "physicalNoise": [
    {"gateType": "CNOT", "sequence": 0, "channel": "AmplitudeDamping", "channelInfidelity": 0.5},
    {"gateType": "CNOT", "sequence": 1, "channel": "Depolarizing", "channelInfidelity": 1.0}
  ]
}
```

At reference channel infidelity `s`, this constructs damping at `0.5*s`, then
depolarizing at `s`, and applies their composed channel at each target.
With `relativePhysicalMetricValues = false`, each configured value is absolute.
A single rule may omit `sequence`; gaps between sequence values are harmless.
One fault is a nonidentity term of the composite decomposition, not a count of its
constituent channels. This adds no ideal gates or cycles. With two-qubit channels
disabled, each CNOT operand receives one composed one-qubit channel. Saved faults
identify the localized target and operation; replay also retains the trial seed.

The same channel can be selected directly:
`DirectComposition(0.5|AmplitudeDamping|1|Depolarizing)[GateLevel]`.
Multipliers are not normalized, and child order and repetitions are preserved.
Its scalar strength is the reference child infidelity `s`; its actual composite
infidelity is computed from the resulting channel, without rescaling the children.
`GetStrength(r)` instead performs the inverse calibration for composite WRST infidelity
`r` on the initial numerically increasing strength branch. Out-of-branch requests
are rejected rather than silently choosing a different construction. The configured
physical metric supplies the child metric; an explicit `AVG|` or `WRST|` prefix
inside `DirectComposition(...)` fixes it in the channel identifier and must match the
configured physical metric when used in localization. Only one- and two-qubit
compositions are supported. Direct state-vector evolution remains unitary-only.

Circuit cycles must have disjoint targets. Imported Stim operations sharing a target
must occupy separate `TICK`-delimited cycles; conflicting targets are rejected during
file loading and encoded localization.

`PlotExtension` defaults to `png` when omitted; `-pe` overrides the INI setting.
`DarkMode = True` gives all figures opaque black backgrounds and light neutral
text/lines while preserving chromatic colors. Ordinary runs default to light mode;
test-generated figures default to dark mode except tests of the light theme.
`DecompositionApproximationTolerance` defaults to `0`. A positive value in `[0,1]`
allows a certified relative PTM deviation for stabilizer-channel quasi-distributions;
the reconstructed channel must remain CPTP and preserve the requested WRST infidelity.
State-vector evolution uses exact unitary channel factors, while density-matrix evolution uses
the exact Kraus channel. These direct backends do not use the stabilizer-channel approximation.
Use `SweepFactors = QuasiDistribution` to visualize the signed decomposition.

`SweepFactors = FaultCount` plots the logical metric against fault count, with
fault-count probability `P(k)` bars on a second axis. Automatic display bounds cover
the configured confidence-level fraction of the full probability distribution, including
zero-fault and zero-variance strata. `FaultCount(a:b)` includes that interval and expands
to retain this probability coverage; `FaultCount(N)` selects the N most probable counts,
and a decimal argument selects counts above that probability threshold. Display bounds
do not alter sampling or invent missing fidelity values. Bars and fidelity curves share
a color, with estimators distinguished by marker shape.
Fit plotting tables retain visible samples and the adjacent clipping segments, including
missing-data gaps; the full collated fit and probability diagnostics remain unchanged.
Plot sessions read staged local tables and publish completed images atomically.
Collation writes indexed `*_FaultCount.bin` products containing sampled statistics and
counts, fitted curves, component aggregates, and `P(k)` or acceptance-conditioned
`P(k|A)`. Visualization loads these products without opening raw trials or rebuilding
distributions. Products are loaded once per view; fits proven identical across strengths
share one stored source and one context-scoped in-memory table. Plotting selects the
visible interval and its neighbors without reopening the product. The complete curve
remains stored. Missing products or changed confidence levels require collation.
Related fault-count plots share one
gnuplot session per strength; independent sessions run in parallel. Small sweeps retain
per-plot jobs to avoid reducing parallelism. Each plot resets its
state and closes its output. Setup, probability retrieval, preparation and rendering times
are reported separately. Fault-count input preparation runs in parallel across distinct
strength directories and uses the saved probability tables. Channel-infidelity comparison plots also render in parallel,
after their input files have been prepared.

Combined metric plots keep configured comparisons together. Circuit, noise channel,
encoding family and simulator select the base color; surface-code distances use
light-to-dark shades within that group. Other encoding parameters retain distinct
colors. Lines default to solid; when comparing decoders, Native and MWPM use solid
and dashed lines, respectively. NIS, IS
and RIS use circles, squares and triangles. Markers identify collated evaluation
points or measured fault strata, not the dense fitted curve. For single-estimator
metric curves, extra markers are omitted when uncertainty is shown as a band.

Long figure headings wrap automatically at field separators or spaces, using the
configured plot width and font size. Existing line breaks are preserved.
Legends with more than twelve entries move below the plot in two columns;
PNG and SVG figures gain vertical space to keep the graph readable.
For log–log channel-infidelity plots, set both `MetricAxisLogScale` and
`SweptAxisLogScale` to `True`, with positive `MinLogicalView` and
`MinPhysicalView`; these are display limits, not replacements for zero estimates.

`ClearCache = True` clears only regenerable derived caches. `ClearData` accepts exact-case module,
submodule, or full identifier targets such as `Data`, `Random`, `CliNR`, or `Nonunitary(2|0)`;
it explicitly clears persisted data/resource artifacts that define a run.

### Circuit and decoder figures

Use `SweepFactors = CircuitDiagrams(10)` to replay saved trials on their original backend.
For visualization only, set `Simulate = False`, `Collate = False`, and `Visualize = True`,
keeping the original circuit, encoding, noise, and data settings.
The count defaults to `10` when written as bare `CircuitDiagrams`. It selects N
accepted and, independently, N rejected records per deduplicated experimental context
across eligible reference strengths and fault strata. Each source's selections choose
a nonempty stratum uniformly, then a remaining record uniformly within it; records
are not repeated. Direct backends have one group per strength. A source supplies fewer
than N records only when fewer are available; unused budget never transfers to the
other source. Thus `CircuitDiagrams(10)` requests 10 accepted plus 10 rejected trials. Use `CircuitDiagrams(0)` to
disable this sweep, or narrow the configured ranges to restrict eligible records.
Strata can be selected repeatedly: fewer than ten strata still yields ten accepted
and ten rejected trials when each source contains at least ten saved records.
Rendering is independent of `Verbose`.

Each saved attempt contains a 64-bit seed and, for sampled-fault runs, its fault configuration.
The resolved circuit, observable order, and CliNR checks are stored in
`Data/<experiment>/ReplaySetup/`. Replay restores this setup and reproduces the attempt
without retrying rejected outcomes. Use the original backend and numerical environment
for reproducible replay.

Direct state-vector and density-matrix records use
`Data/<experiment>/<strength>/Direct/trials_data.bin.zst` and
`Direct/cumulative_stats.bin`. Sampled-fault records use `<k>_data.bin.zst` and
`<k>_cumulative_stats.bin` under the strength directory.
Figures are written beneath
`Results/Visualizations/CircuitDiagrams/<experiment>/<strength>/{Direct|k_<k>}/`,
grouped by invocation, source, and selected record. These roots follow
`DataDirectory` and `ResultsDirectory`.
The conceptual circuit is rendered once per resolved experiment and invocation at
`<experiment>/<invocation>/Conceptual/`; each stratum's `conceptual.txt` gives its
relative PDF path. Shared CliNR overhead components are deduplicated before replay.
The conceptual PDF is outside both trial budgets. `<experiment>/<invocation>/selection.tsv`
records each selected reference, stratum, accepted/rejected source, trial seed and relative output path.
Composite memory configurations retain separate budgets for their concrete preparation contexts.
Replay preparation is context-local; noise maps and decoder weights are reused across
fault-count strata at the same strength, while shared resource-cache updates remain protected.
Strength changes refresh existing decoder weights and retain component readout contexts;
MWPM single-fault lifts are rebuilt only if their active fault support changes.
Fault calibration and MWPM topology reuse validate the exact prepared model, ordered
localized sites, placement and operation support. Probability-only weight changes do
not invalidate calibration. Replay still rejects saved-contribution mismatches.
Context preparation precedes the parallel rendering loop, leaving workers available for
parallel decoder construction. Validated MWPM topology can be reused without regenerating
fault outcomes when its resolved model identity and file checksum match.
Saved-record selection is uniform across records, regardless of compressed batch size.
Trial export maintains a regenerable `.diagram-index` sidecar with frame offsets and
record counts. Selection reads only batches containing selected records and constructs
only those records, while validating the whole decoded batch. A missing or damaged
index, or changed source size/time, triggers a validating scan. Raw data is not modified,
and an unwritable sidecar does not prevent rendering.
Circuit PDFs merge continuous live wires and reuse identical vector pages and TikZ-drawn
symbols. Independent contexts and renderer processes run in parallel. Fonts, geometry,
common page widths, and the independently renderable `circuit.tex` are preserved.
Using Cairo/Poppler, C++ encodes unique vector pages and assembles
trial PDFs directly; LaTeX draws only reusable symbols and unsupported pages.
PDF assembly overlaps topology and decoding exports; a trial is reported complete
only after all its requested outputs succeed.
Pages outside the native compositor's supported syntax use optimized TeX batches,
with small diagrams compiled directly.
Shared symbols include their style and label; identical fallback pages also reuse their
compiled artwork, keyed by complete source and preamble. Mutable drawing state remains job-local.
Independent symbol-atlas chunks publish reusable artwork as soon as each chunk is
ready. Pages and PDFs are assembled as their own dependencies arrive; an unrelated
slow symbol does not hold every document in the batch. Generated fault enclosures
use precomputed, fixed-point zigzag paths with the same PGF geometry.
Long generated wire paths are scanned directly rather than matched as whole
pages with regular expressions; unsupported commands still use the TeX fallback.
The generated recovery flowchart is one reusable vector symbol, so its final page
can use native assembly without redrawing the entire page in LaTeX.
Native batches also resolve repeated wire/grid coordinates once, retaining direct
page strokes so drawing order, styles, and thin-line rendering are preserved.
Native LaTeX intermediates use an automatically removed local temporary directory.
Failed compilations retain their source and diagnostics in the results directory;
successful native PDFs are published only after the complete document is written.
`PageCache/` retains page counts and symbol measurements (`resolved.metrics`). The TeX
assembly path also exports page sources, cached PDFs, and `circuit-assembly.tex`.
Unless `Quiet` is enabled, rendering reports the deduplicated context count, diagram-count
upper bound, completed diagrams, and layout, LaTeX, native, topology, and decoding timings.
The final circuit summary separates elapsed wall time from summed parallel-worker times
for setup, record selection, replay, directories, and rendering. Native timings distinguish
artwork-cache waits, preparation, PDF encoding, and publication; overlapping worker times
must not be added together as elapsed batch time.
Plot-session timings separate local staging, renderer execution and final publication.
Frame timings separate loading, PNG encoding, publication, PNG-consumer callbacks,
and raw-pixel producer registration. Deferred row conversion is included in animation
input preparation, not producer registration.
Animation transport timings separate input preparation, feeding (including backpressure),
and remaining encoder completion; they do not identify pure codec CPU time.
Each stratum is submitted after replay validation, reusing the invocation's artwork caches.
TeX layout runs in the PDF branch without holding up topology or decoding plots.
A bundle is counted only after its PDF, static plots and all MP4s have succeeded.

- **Circuit diagrams:** TeX/PDF with dashed ideal operations, red fault enclosures,
  and signed outcomes/probabilities for explicit measurements.
- **Topology:** Steane's triangular layout and surface-code plaquettes, with blue X
  and yellow Z checks. Reused Steane ancillas move schematically, not through physical SWAPs.
  Animations are seekable MP4s at 1 fps; FFmpeg is required. Shared body/header PNG layers are retained.
  Fault substeps have separate frames, mapped to simulation cycles in `topology_frames.tsv`.
  Identical topology frames across experimental contexts in one visualization run
  are drawn once and shared; exact keys include drawing content and render settings.
  Graph bodies and cycle-title strips are also reused independently without changing
  the frame sequence. One immutable native-pixel representation is cached per layer;
  fully composed animation PNGs are not materialized during bundle generation.
  `CircuitDiagrams/SharedFrames/<invocation>/TopologyFrames/` stores the shared PNGs,
  while each trial's `topology_frames.tsv`
  records the complete sequence, timing and relative body/header paths. The header PNG's
  height defines the rows replacing the body's blank title area; a dash denotes a complete
  standalone image without a header. Keep the shared directory with the trial exports. One
  encoding pass produces the MP4. Shared read-only body/title mappings feed consecutive
  pixel strips, converting rows on demand instead of storing a second mapped RGBA
  representation. The encoder transport uses temporary row groups; it does not
  stage complete videos or decode PNGs in FFmpeg. Producers own their mappings until
  consumption finishes; the OS manages mapped-page residency.
  The non-compositing path streams PNGs.
  The manifest remains usable independently.
  Independent exports run in parallel; each FFmpeg process uses single-threaded
  input decoding and filtering to avoid competing machine-wide thread pools.
  H.264 encoder threading is retained to preserve its reconstructed pixels.
- **Decoding:** Separate `XCheck` (detects Z errors) and `ZCheck` (detects X errors) views.
  Layer edges use batched segments. Combined animations retain reusable PNG layers and use
  the same one-second streaming MP4 encoder as topology exports.
  Graph bodies and title strips are shared in the invocation's
  `DecoderFrames/` directory. Identical complete frames share raw-pixel producers, combining separately
  rendered cycle labels losslessly without writing a full PNG. Every cycle is retained;
  the full plotting source remains independently renderable.
  Serialized PNG bytes are published atomically without an intermediate PNG copy
  or per-frame thread creation; independent exports remain parallel. Complete frames
  share mapped encoder pixels. Completion waits for publication and encoding.
  Each trial retains `<decoder>_frames.tsv` with ordered relative body/header paths
  and one-second timing, without per-frame links or copies. `ComposePlotFrames()` can
  materialize a requested layer pair as a standalone PNG. Keep `SharedFrames` with
  the trial exports. Direct standalone PNG exports additionally support FFmpeg concat
  timelines; layered bundle exports use their composition tables instead.
  Detector positions and layer assignments are cached independently of observed defects;
  overview and full-connectivity images are generated in one renderer batch per bundle,
  preserving trial-dependent edge visibility and drawing order.
  Disposable plotting, layer, pixel and PDF-atlas scratch uses unique directories under
  `LogsDirectory/Temporary`, with no fallback to the system temporary directory.
  This applies even when ordinary logging is disabled. GNUplot, LaTeX and FFmpeg receive
  job-local temporary directories without changing the parent process environment.
  Published layers leave scratch immediately; decoded pixels are shared by active animations
  and released after their last use, rather than retained for the whole visualization run.
  Scratch is removed on normal completion and exception unwinding; cleanup failures are reported.
  A forcibly terminated process can leave its own scratch directory for later manual removal.
  Never remove scratch belonging to an active process. Final outputs, shared manifest layers,
  replay sources and data remain in their configured directories. Destination-side `.part`
  files are short-lived atomic-publication intermediates, not retained rendering caches.
  Detector events are red, corrections green, and surface-code spatial boundaries yellow.
  The uncluttered overview retains every selected detector edge; `_full` views retain all
  detector-edge classes. Private MWPM routing nodes are collapsed back to detector endpoints.
  TSV tables preserve detector events, edge causes, and predictions. Only decoders contributing
  a result are displayed; an internal native baseline is not shown as an MWPM result.
  Detector metadata is validated before rendering. Steane figures omit inactive,
  unresolved reference nodes supported only by artificial boundary edges, without
  changing decoder calculations or selected corrections.
- **Steane MWPM decoding:** Checks are grouped by syndrome round. Green edges show the selected
  graph path; `single-fault lift` identifies an unambiguous calibrated fault-column selection.
  Preparation checks, when present in the model, have their own labeled layer.
  Open gray endpoints are matching-graph boundary nodes, not physical code boundaries.
  Returned labels are logical readout-parity tags, not physical correction gates.
- **Native Steane decoding:** Measured syndrome histories and, for analytical recovery,
  terminal marginal probabilities—not extra measurements or a joint distribution.
  Production fidelity readout uses sampled registers, so its view shows the syndrome-lookup
  prediction rather than an analytical recovery marginal.
  Sampled-readout predictions do not include the complete final Hamming correction.
  No matching graph is invented for native decoders; None and CliNR add no decoder views.

Detector events use the encoding's references, including Pauli-frame signs.
With fixed +1 references, the first event is a negative check parity; subsequent events
are changes between rounds. Prediction coordinates follow the decoder's convention,
and displayed surface-code boundary endpoints are schematic.

### CliNR conditional contributions

CliNR stabilizer runs analytically average internal measurement histories for each
accepted fault configuration. A symbolic Pauli frame tracks measurement collapse,
resets, and the prescribed teleportation corrections through the remaining circuit.
Binary acceptance and readout constraints give the conditional survival probability;
signed Pauli queries retain their signs. Importance weights and trial counts follow
the sampled attempts and their actual acceptance decisions. This analytical averaging
applies to stabilizer runs; ordinary sampled joint survival uses the measured signs.

The saved seed reproduces one reference history. Its visualized gates and
outcomes are not an assertion that the configuration-averaged result was observed
on that history. Replay recomputes the same conditional contribution. The programmatic
`CliNR::SetOutcomeAnalysisEnabled(false)` switch is for sampled-reference comparisons,
not an INI setting. Keep results from different analysis policies separate.

## 🔌 Extensibility Guide

### Adding a New Encoding

1. **Create the header file** (`src/Simulation/Encoding/MyCode.hpp`):

```cpp
#include <Simulation/Encoding/EncodingBase.hpp>

class MyCode : public EncodingBase {
  public:
    MyCode(
        const std::string& encodingArgs,
        const std::string& simulatorIdentifier = "StabilizerState");

    void EncodeCircuit(
        Noise& noise) override;
    Simulator EncodeState(
        const PauliEigenstate& initializationState,
        Noise& noise,
        const std::string& simulatorIdentifier) override;
    std::unique_ptr<EncodingBase> Clone() const override;
    static std::string NormalizeArgumentFormat(
        const std::string& encodingArgs);
};
```

2. **Register the implementation**:

- Include `MyCode.hpp` and add `MyCode` to `ENCODING_SUBMODULES` in `Encoding.hpp` so it can be constructed and targeted by `--clear-data`.
- Add construction and argument-normalization branches in `Encoding.cpp`:

```cpp
else if (encodingType == "MyCode") {
  encodingBase = std::make_unique<MyCode>(encodingArgs, simulatorIdentifier);
}

// In ConstructEncodingIdentifier(...):
else if (encodingType == "MyCode") {
  encodingArgs = MyCode::NormalizeArgumentFormat(encodingArgs);
}
```

### Adding a New Noise Channel

1. **Create the header file** (`src/Simulation/Noise/Channel/MyChannel.hpp`):

```cpp
#include "ChannelBase.hpp"

class MyChannel : public ChannelBase {
  public:
    MyChannel(
        const std::string& channelArgs,
        const std::tuple<double, double, std::size_t>& noiseRange);
    static std::string NormalizeArgumentFormat(
        const std::string& channelArgs);

  protected:
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override;

    std::unique_ptr<ChannelBase> Clone() const override;
};
```

2. **Register the implementation**:

- Include `MyChannel.hpp` in `Channel.cpp` and add `MyChannel` to `CHANNEL_SUBMODULES` in `Channel.hpp`.
- Add construction and argument-normalization branches in `Channel.cpp`:

```cpp
else if (channelType == "MyChannel") {
  channelBase = std::make_unique<MyChannel>(channelArgs, noiseRange);
}

// In ConstructChannelIdentifier(...):
else if (channelType == "MyChannel") {
  channelArgs = MyChannel::NormalizeArgumentFormat(channelArgs);
}
```

### Adding a New Decoder

1. **Create the header file** (`src/Simulation/Decoding/MyDecoder.hpp`):

```cpp
#include "DecoderBase.hpp"

class MyDecoder : public DecoderBase {
  public:
    MyDecoder(
        const std::vector<FaultEvent>& faultEvents,
        const Noise& noise);

    std::unordered_map<QubitCoordinates, std::vector<char>> Decode(
        const std::vector<Detector>& defects) override;
    std::unique_ptr<DecoderBase> Clone() const override;
};
```

2. **Register the implementation**:

- Include `MyDecoder.hpp` and add `MyDecoder` to `DECODING_SUBMODULES` in `Decoding.hpp`.
- Add the appropriate construction branch to each supported initialization path in `Decoding.cpp`, including context construction when the decoder supports it:

```cpp
else if (decoderType == "MyDecoder") {
  decoders[decoderIdentifier] = std::make_unique<MyDecoder>(faultEvents, noise);
}
```

## 📊 Performance Features

- **Parallel Processing**: C++23 implementation with TBB-backed parallel runtime support
- **Memory Optimization**: Efficient data structures and caching mechanisms
- **Lazy Evaluation**: On-demand computation of expensive operations
- **Caching System**: Persistent storage of computed results
- **Adaptive Sampling**: Intelligent sampling strategies for convergence

## 🔬 Research Applications

FaultSim is designed for research in:
- **Fault-tolerant quantum computing**
- **Quantum error correction code design**
- **Noise model analysis**
- **Decoder algorithm development**
- **Quantum circuit optimization**
- **Threshold analysis**

## 📈 Output and Analysis

FaultSim generates simulation outputs:

- **Accepted trial data** with estimator values, measurement seeds, and sampled faults when applicable
- **Rejected attempts**, when retained by an encoding, with their own seeds and faults
- **Replay setup** with the resolved circuit, ordered readouts, and encoding-specific checks
- **Statistical analysis** with confidence intervals
- **Automated visualization** using GNUplot and LaTeX, with FFmpeg MP4 animations for circuit bundles
- **Convergence analysis** and error estimation
- **Performance metrics** and timing information

Accepted and rejected records use Zstandard compression. Their binary layout is documented by
`WriteCompressedTrialDataBatch` and `WriteCompressedRejectedConfigurationBatch` in
`ExperimentHelpers.hpp`. Fixed-width fields use host binary representation; these
files are not an architecture-independent interchange format.

Rejection-sampling coverage is cached independently of the requested output range.
Each configured physical-metric point is assigned to a compatible cached reference;
collation restricts that choice to references with stored data. A new output range
does not by itself require new sampling when compatible reference data cover it.
Saved-trial visualization uses the same quantized coverage boundaries as sampling;
shared endpoints retain their established owner, including single-point requests.
Jointly simulated composite circuits also save complete coverage partitions under
each component identifier. Component results can therefore be collated independently,
without loading the parent configuration. Existing component partitions retain their
precedence, and repeated preparation does not duplicate identical snapshots.

Within one collation run, parent configurations reuse shared concrete results only
while the expected files exist and analysis settings and input-file metadata still
match. These checks precede experiment construction. With
`ForceCollation = True`, each concrete result is regenerated on its first use, then
reused while fresh; each parent's aggregation is still performed. This reuse does
not carry over to a new invocation or different analysis settings.
Input freshness uses paths, sizes and modification times, not content checksums;
same-size edits preserving timestamps are not detected. Resource-directory paths
are included in the settings, but resource-file contents are not snapshotted.

Fault-count fits retain a measured right endpoint when its confidence-interval half-width
meets either the absolute or relative precision criterion set by
`ConvergenceThreshold`. An unresolved observed endpoint instead uses **0.5** as a fixed assumed anchor.
An endpoint with accepted trials whose signed importance weights sum exactly to zero
also uses the **0.5** anchor: its normalized estimate is undefined, not a precise zero.
Collation records this decision and omits that undefined observation from the exact-data
table; raw trial data are retained. No neighbouring-point rule or near-zero threshold is used.
A genuinely missing endpoint observation remains an error, not permission to invent an anchor.
The assumed anchor's uncertainty is not propagated.
A resolved endpoint with nonzero variance is propagated through bootstrap refits.
Collation parallelizes bootstrap fits and uncertainty-curve evaluation independently
of `Parallel`, which controls only simulation workers. Visualization also always uses
parallel execution for independent rendering jobs; neither stage has a serial toggle.

Repeated channel construction reuses parsed resource indexes when their file contents
match. Avoid modifying these files externally while a run is using them.

`CurveFitting = None` disables the additional
physical-metric curve fit, not the fault-count modeling used during collation.
Fits are constructed separately for constituent circuits before average or worst-case
aggregation. Parameter-dependent conditional fidelities retain separate fits at each
physical-metric value; only the fault-probability scaling metadata is shared.

Let `t` be the quick-simulation ideal-fault bound, `q` the decoder-supported logical
suppression order, and `alpha` the weighted log-log slope of expected fault count
against channel infidelity. Scaling uses weights `exp(-E[k])` to emphasize the
low-fault regime. When `q - alpha*(t+1) > 1e-3`, and the asymptotes differ,
set `m = max(t+1, ceil(q/alpha))` and constrain the existing logistic shape:

- `m-1-t <= B <= m-t-0.001`;
- `q+0.9 <= G <= q+1`;
- `C >= 6*(m-1)*h(G)`, where
  `h(G) = (G+1)^2/(4*G) * ((G-1)/(G+1))^((G-1)/G)`.

The onset bound keeps integer fault counts below `m` ideal. The coupled scale
bound limits the maximum transition slope, allowing a broader transition as more
fault counts are protected. These are shared calibrated bounds, not
channel-specific tuning or a guarantee of accuracy for every noise model.
The fit still minimizes error against its own sampled constituent data.
Without supported distance/scaling metadata or a suppression deficit, the
ordinary fit is retained. Nominal fits, bootstrap refits, and covariance samples
use the same bounds and the existing normalized endpoint-excess limit of `1e-3`.
Invalid distributions and infeasible constrained fits are rejected explicitly.

Here `q = floor((d-1)/2) + 1` for the smallest applicable advertised distance of a
distance-preserving decoder; it is not fixed to two. The current `t` instead comes
from the quick-simulation shortcut and is zero when that shortcut is disabled or
not supported by every configured decoder.

Covariance-based uncertainty currently requires at least three fitting rows and
2,000 valid parameter draws from at most 200,000 Gaussian proposals. If the row or
covariance checks fail, or too few proposals satisfy the constraints, the fitted-curve
uncertainty contribution is omitted. Its exported fault-count intervals then have zero
width; that does not establish statistical certainty. Conditional-distribution uncertainty
can still contribute to the projected logical estimates. Endpoint-bootstrap exhaustion
instead raises an error.

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details on:
- Code style and standards
- Documentation guidelines
- Pull request process

## 🙏 Acknowledgments

- **ALGLIB** for numerical optimization
- **Eigen3** for linear algebra operations
- **TBB** for parallel runtime support
- **PyMatching/libstim** for MWPM decoding
- **QuEST** for quantum simulation support
- **SCIP**, **SCS**, **GLPK**, **NLopt**, and **COIN-OR CLP/CoinUtils** for optimization routines
- **GNUplot** for visualization

## 📞 Support
For questions, issues, or contributions, please contact:
- **Mark Myers II**: [mbmyersii@u.nus.edu](mailto:mbmyersii@u.nus.edu)
