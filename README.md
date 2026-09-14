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

Batched gate and reset targets are ordered occurrences. Repeated targets and overlapping
pairs execute sequentially across backends; disjoint batches retain their fast path.
Two-qubit occurrences require distinct targets and complete pairs.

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
- **GNUplot** for visualization output

CMake fetches the remaining C++ dependencies, including argparse, inipp, nlohmann-json, ALGLIB, SCS, SCIP, QuEST, PyMatching/libstim and GoogleTest. No Python interpreter, development headers, Qiskit, or pybind11 is required.

Optional rendering and documentation tools:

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

If upgrading a checkout that previously embedded Python, use a fresh build directory
(for example, replace `build` with `build-native` in these commands). This avoids
reusing the old build configuration; no Python environment setup is needed.

### Testing

Build and run the native tests:

```bash
cmake --build build --target tests -j
ctest --test-dir build --output-on-failure
```

The test binary also runs directly without environment setup. Run it from the build
directory to use the same working directory as CTest:

```bash
(cd build && ./FaultSimTests)
```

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

# Visible logical-metric limits; these do not change the simulated data.
MinLogicalView = 0.0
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
# Add CircuitDiagrams(N) to replay up to N saved records per source and group;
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

# Enable parallel execution where supported.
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
`PlotExtension` defaults to `png` when omitted; `-pe` overrides the INI setting.
`DarkMode = True` gives all figures opaque black backgrounds and light neutral
text/lines while preserving chromatic colors. Ordinary runs default to light mode;
test-generated figures default to dark mode except tests of the light theme.
`DecompositionApproximationTolerance` defaults to `0`. A positive value in `[0,1]`
allows a certified relative PTM deviation for stabilizer-channel quasi-distributions;
the reconstructed channel must remain CPTP and preserve the requested WRST infidelity.
State-vector evolution uses exact unitary channel factors, while density-matrix evolution uses
the exact Kraus channel. These direct backends do not use the stabilizer-channel approximation.
Use `SweepFactors = QuasiDistribution` to visualize the signed decomposition;
`ExactDistribution` is no longer a supported selector.
`SweepFactors = FaultCount` plots the logical metric against fault count, with
fault-count probability `P(k)` bars on a second axis.

`ClearCache = True` clears only regenerable derived caches. `ClearData` accepts exact-case module,
submodule, or full identifier targets such as `Data`, `Random`, `CliNR`, or `Nonunitary(2|0)`;
it explicitly clears persisted data/resource artifacts that define a run.

### Circuit and decoder figures

Use `SweepFactors = CircuitDiagrams(10)` to replay saved trials on their original backend.
For visualization only, set `Simulate = False`, `Collate = False`, and `Visualize = True`,
keeping the original circuit, encoding, noise, and data settings.
The optional count defaults to `10` when written as bare `CircuitDiagrams`. It limits
records per source (accepted or rejected), per strength and fault stratum; direct
backends have one record group per strength. Use `CircuitDiagrams(0)` to disable
this sweep, or narrow the configured ranges to reduce output.
Rendering is independent of `Verbose`.

Each saved attempt contains a 64-bit seed and, for sampled-fault runs, its fault configuration.
The resolved circuit, observable order, and CliNR checks are stored in
`Data/<experiment>/ReplaySetup/`. Replay restores this setup and reproduces the attempt
without retrying rejected outcomes. It requires a compatible backend and numerical
environment; seeds do not guarantee bitwise portability across versions.
Regenerate trial data written before saved-seed support.

Direct state-vector and density-matrix records use
`Data/<experiment>/<strength>/Direct/trials_data.bin.zst` and
`Direct/cumulative_stats.bin`. Sampled-fault records use `<k>_data.bin.zst` and
`<k>_cumulative_stats.bin` under the strength directory.
Figures are written beneath
`Results/Visualizations/CircuitDiagrams/<experiment>/<strength>/{Direct|k_<k>}/`,
grouped by invocation, source, and selected record. These roots follow
`DataDirectory` and `ResultsDirectory`.

- **Circuit diagrams:** TeX/PDF with dashed ideal operations, red fault enclosures,
  and signed outcomes/probabilities for explicit measurements.
- **Topology:** Steane's triangular layout and surface-code plaquettes, with blue X
  and yellow Z checks. Reused Steane ancillas move schematically, not through physical SWAPs.
  GIFs run at 1 fps; FFmpeg also enables seekable MP4s and retained PNG frames.
  Fault substeps have separate frames, mapped to simulation cycles in `topology_frames.tsv`.
- **Decoding:** Separate `XCheck` (detects Z errors) and `ZCheck` (detects X errors) views.
  Detector events are red, corrections green, and surface-code spatial boundaries yellow.
  The uncluttered overview retains every selected detector edge; `_full` views retain all
  detector-edge classes. Private MWPM routing nodes are collapsed back to detector endpoints.
  TSV tables preserve detector events, edge causes, and predictions. Only decoders contributing
  a result are displayed; an internal native baseline is not shown as an MWPM result.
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
signed Pauli queries retain their signs. Fault sampling, actual rejection decisions,
importance weights, and trial counts are unchanged. Direct backends retain their
existing execution, and ordinary sampled joint survival uses the measured signs.

The saved seed still reproduces one reference history. Its visualized gates and
outcomes are not an assertion that the configuration-averaged result was observed
on that history. Replay recomputes the same conditional contribution. Regenerate
affected trial data and cumulative statistics after this estimator change; the
binary storage layout is unchanged. The programmatic
`CliNR::SetOutcomeAnalysisEnabled(false)` switch is for sampled-reference comparisons,
not a new simulator or INI setting. Do not mix results from different policies.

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
- **Automated visualization** using GNUplot and LaTeX, with optional FFmpeg topology videos
- **Convergence analysis** and error estimation
- **Performance metrics** and timing information

Accepted and rejected records use compact integer fields and independently appended
Zstandard level-9 frames. Their exact byte layout is documented by
`WriteCompressedTrialDataBatch` and `WriteCompressedRejectedConfigurationBatch` in
`ExperimentHelpers.hpp`. Fixed-width fields use host binary representation; these
files are not an architecture-independent interchange format.

Rejection-sampling coverage is cached independently of the requested output range.
Each configured physical-metric point is assigned to a compatible cached reference;
collation restricts that choice to references with stored data. A new output range
does not by itself require new sampling when compatible reference data cover it.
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

Fault-count fits retain a measured right endpoint when its confidence interval
meets either the absolute or relative precision criterion set by
`ConvergenceThreshold`. An unresolved endpoint instead requires the unweighted
accepted-trial mean at that same fault count as a fixed assumed anchor; there is
no automatic 0.5 fallback. The assumed anchor's uncertainty is not propagated.
A resolved endpoint with nonzero variance is propagated through bootstrap refits.
Bootstrap inputs are generated serially, fitted with `std::execution::par`,
and retained in attempt order. Bounded batches preserve the serial stopping rule
without reducing the number of uncertainty samples. This fit concurrency is
independent of the `Parallel` setting, which controls simulation workers; the
standard-library backend selects fit concurrency.
Covariance-based uncertainty draws are also generated serially; their curve rows
are evaluated with `std::execution::par_unseq`, preserving sample pairing and the
existing physical-projection summation order.

Repeated channel construction shares immutable parsed membership and strength
indexes when the five source index files have identical contents. The files are
still read on each load; reuse avoids parsing and rebuilding the index containers.
Reuse retains the most recent channel directory and compares bytes rather than timestamps.
Per-instance membership overrides and resolved strengths preserve local updates
and failed-payload recovery; operator and distribution payloads remain local.
Index reads are serialized with in-process writes. This is not a transaction
against external processes modifying files concurrently. Incomplete membership
tails are ignored; incomplete strength records are rejected.

`CurveFitting = None` disables the additional
physical-metric curve fit, not the fault-count modeling used during collation.
When decoder-supported suppression-order constraints apply, optimization starts
from the ordinary fault-data fit with a positive numerical lower bound on scale.
The order calculation accumulates logistic losses directly to preserve tiny positive
infidelities. Invalid distributions and fits violating order or endpoint constraints
are rejected.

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
