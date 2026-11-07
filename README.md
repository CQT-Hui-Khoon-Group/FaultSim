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
│       │   │   ├── JointComposition.hpp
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
├── scripts/                      # Dependency installer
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
- **`BellPair`**: Bell-state preparation and fidelity or Pauli-correlation measurements
- **`Random`**: Random Clifford circuit generation
- **`CircuitFile`**: File-backed circuit layout loading

File-backed data paths include a fingerprint of the parsed circuit contents. Replacing
`example.stim` with different gates selects a new identity even if the filename and
timestamp are unchanged; comments do not change that identity. A constructed circuit
retains the identity of the layout it loaded. Older filename-only data is not deleted
or silently reused under the new identity. Circuit-specific data, collated-result and
identity-cache directories also retain `circuit-identity.json`: reuse compares the
complete canonical layout as well as its fingerprint. Resolving a new file-backed
filesystem identity creates this small metadata record. Missing or mismatched
metadata in an existing directory is an error; existing artifacts are never relabeled
as belonging to the new circuit.

**Extensibility**: Add new circuit types by inheriting from `CircuitBase` and implementing the required interface.

### 2. Encoding System (`src/Simulation/Encoding/`)

The encoding system implements quantum error correction and mitigation schemes:

- **`EncodingBase`**: Abstract interface for all encoding schemes
- **`ErrorCorrectionCodeBase`**: Shared base for QEC code implementations
- **`CliNR`**: CliNR error-mitigation protocol
- **`RotatedSurfaceCode`**: Rotated surface code with configurable distances; requires `MWPM`; `Native` is unsupported
- **`SteaneCode`**: 7-qubit Steane code implementation
- **`None`**: Identity encoding (no error correction)

**Extensibility**: Implement a new scheme by inheriting from `EncodingBase` and implementing its pure virtual circuit/state encoding and cloning interface. Each concrete encoding explicitly registers its supported decoders and any distance-preserving guarantees; neither base class supplies defaults. Error-correction-specific subclasses may additionally provide syndrome extraction and fault outcomes; mitigation and identity schemes need not do so.

Workflow stages skip unsupported encoding–decoder pairs; simulation warns about removed decoders and skips configurations with no supported selections. Direct circuit construction remains strict.

CliNR parent identifiers use `CliNR(overhead)` or `CliNR(overhead|a:b)`. Before simulation, each parent is resolved into reusable concrete `CliNR(t|i)` components, where `t` is the subcircuit count and `i` identifies a selected stabilizer set. CliNR reports correction through the `Native` decoder identifier and may retain rejected fault configurations for rejection-sampling statistics.

CliNR and FourTwoTwo test each sampled fault configuration on every requested initialization.
Complete passes continue until each initialization has accepted at least once, or until
`MaxAttemptsPerTrial` (default 100) fault configurations were tried; initializations still unaccepted
then contribute only their rejections. Accepted / attempted counts estimate `P(A|k)` for any limit, so
the limit bounds the work and memory of one run, not the estimate. All acceptances and rejections are
retained; `proposal_groups.jsonl` sidecars record their shared-proposal membership by seed.

#### Logical Clifford compilation

Steane logical-body gates are compiled according to the encoded Pauli convention:
logical `S` uses transversal physical `St` (and conversely). The remaining Clifford
labels follow the same convention; `CY` and `XCY` also include their required
control-block Pauli correction. Ideal inverse logical bodies use this same mapping.
Physical ideal preparation and single-idle-memory readout circuits are unchanged.

`RotatedSurfaceCode(d)` compiles nontrivial Clifford bodies into square-grid
nearest-neighbor surgery: physical H deformation, ancilla-mediated CNOT, and S
via extension, splitting and protected in-place Y readout. Compound
Cliffords use these generators; there is no nonlocal transversal fallback.
Logical data occupy consecutive diagonal cells. Temporary workspace is created
and consumed inside each primitive; no unused encoded patch is retained.
Neighboring inputs use one CNOT surgery; longer-range interactions use physical
surgery SWAPs and restore the placement afterwards. Signed measurement products determine detector
events and output Pauli-frame corrections in simulation, calibration and replay.
Compilation shares the exact Pauli-flow basis and endpoint factorization across
queries on the same physical body or stage. This avoids repeated elimination
without introducing a persistent cache or changing the physical schedule.
Ideal survival readout of a nontrivial body evaluates its propagated logical Pauli
operators. Ideal single-idle-memory preparation and observation retain their
dedicated circuits.

#### Surface-code preparation and memory

Noisy logical Y initialization uses the time reverse of the protected in-place
Y readout: mixed-basis resets, boundary holds, and the inverse walking transition.
A standalone Y preparation stays within one patch and takes `floor(d/2)+2`
physical stages; stages are not all equal-duration syndrome rounds. No preceding
logical S gate or separate X-prepared resource is needed. Reset/measurement duality
and inverse Clifford gates preserve the physical nearest-neighbor schedule; signed
preparation outcomes are propagated as Pauli-frame corrections, including for
negative-Y preparation and subsequent Clifford gates. Ideal preparation is
unchanged. The direct noisy-Y path is used only when the localization policy
requests noisy logical endpoints; it also supports an idle logical body.

Both built-in `CircuitLevel` and `CodeCapacity` keep logical memory initialization
and observation ideal. Circuit-level idle memory has `d` noisy syndrome rounds.
Code-capacity idle memory has one eight-layer ideal syndrome round, with data-only
noise at its first cycle. Thus ordinary `Memory(+Y)` does not execute the noisy-Y
preparation/readout construction above. The "Spacetime output" subsection under
"Circuit and decoder figures" describes how these intervals are displayed.

#### Surface-code resource accounting

Disjoint idle-patch check rounds overlap active surgery stages without shortening
primitive holds. Exports compare this deterministic schedule with the valid serial
idle-check baseline; no global optimality is claimed. Counts include physical
depth, peak stage-live sites, distinct layout sites, syndrome-readout layers and
occupied physical-qubit cycles. The latter sums each stage's live data, check and
operation sites times its full duration, including idle occupancy. Conceptual patch-round
volume is a separate quantity. Hardware may require all distinct layout sites even
when the peak occupied set is smaller.

`EncodingBase::GetCodeDistances()` reports X/Z code distances. Noise-aware correction
and suppression-order calculations derive correctable-error limits from these distances.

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
- **`JointComposition`**: Right-to-left composition, jointly calibrated to the requested composite infidelity while preserving relative child WRST infidelities
- **`ScaledComposition`**: Left-to-right composition at multiplier-scaled reference-child infidelities; the resulting composite infidelity is measured independently of that reference
- **`PauliTwirling`**: Pauli-twirled channel approximations

#### Localization (`src/Simulation/Noise/Localization/`)
- **`LocalizationBase`**: Abstract noise localization interface
- **`CircuitLevel`**: Realistic circuit-level noise
- **`CodeCapacity`**: First-cycle noise in each encoded segment, excluding measured sites whose first non-idle operation is reset or measurement; unmeasured prepared data remain noisy, as do input data measured after unitary evolution during deformation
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

`MWPM` and `MWPM(Adaptive)` use the configured channel's operation probabilities.
Their fault tables cover the operations the channel samples at each configured point.
Channels whose exact decomposition comes from the stable channel regions, and whose
fault mix changes with strength, use the stable supports across the configured range.
`MWPM(UniformGeneral)` assumes a uniform mixture over the existing nonidentity
Clifford/reset catalogue; `MWPM(UniformPauli)` uses uniform nonidentity Paulis.
Both uniform modes use the localized sites, their actual one- or two-qubit arity,
and their scalar `ChannelInfidelity(AVG)` or `ChannelInfidelity(WRST)` values.
The physical simulation retains its configured channel.
Encodings supporting MWPM accept all three modes through the `Decoders` setting.

UniformGeneral exactly reduces the Clifford mixture to weighted Paulis: calibration
uses identity plus 3 Paulis and 6 resets for one qubit, or identity plus 15 Paulis
and 30 resets for two qubits.
Each reset keeps its original weight; adjusted identity probability preserves total
mass. Identity calibration retains intrinsic cross-basis readout randomness.
Joint detector/logical effects are combined before graph construction.
The two-qubit reset catalogue retains its original axis/sign convention. Uniform
weights match across channels with identical circuit/readout contexts, localized
schedules, and scalar metrics. Compatible topology is reused across strengths. Initial calibration can still be
expensive, with progress reported through the existing logging controls.

The uniform mixture parameter is derived from its own metric, with targets outside
its attainable range rejected. Uniform modes have separate result/cache identifiers.
`--clear-data 'MWPM(UniformGeneral)'` or `--clear-data 'MWPM(UniformPauli)'` clears
the selected mode's topology caches; `MWPM` and `Decoding` target all MWPM modes.
Uniform modes carry no certified distance-preservation guarantee. MWPM uses singleton
fault models; multi-fault Clifford interactions can exceed that approximation.

For explicit Pauli readouts, MWPM preserves the vector of requested joint-observable
parities; corrections indistinguishable under those measurements share a label.
For example, X on either Bell qubit flips ZZ, while X on both preserves it. This
uses Pauli anticommutation without assuming an output state. Raw calibrated outcomes
and their probabilities are unchanged. Fidelity contexts and construction without
a readout context retain full-frame decoding. Returned corrections are representatives
for the requested parities; unmeasured logical observables remain unspecified.
Conflicting predictions for a requested parity still use ordinary matching.
Readouts are selected before fault-cache contexts are coalesced, so aggregate
memory requests retain every configured observable even when calibration is shared.

Rotated-surface-code memory and surgery calibration use one symbolic stabilizer
execution per literal fault configuration. Shared affine measurement bits preserve
joint detector/logical correlations, including reset effects on entangled qubits.
Binary elimination removes invisible and dependent decisions before enumerating
distinct output patterns; it does not sample, twirl, or truncate the distribution.
The number of explicit outcomes can still grow exponentially in the output rank.
Other encodings retain the exact conditioned-branch calibration path. Fault-independent
clean readout is shared within a calibration batch; fault-cache formats are unchanged.

MWPM edge probabilities are each fault's share of the total sampling probability at the
decoder's reference strength, so only the ratios between faults set the weights; with fixed
ratios (Depolarizing, StochasticStabilizer) the weights do not change with strength.
Synthetic boundary edges, added for detectors that no single fault flips alone, keep their
fixed probability of 1e-12 in every MWPM mode and at every strength.
Steane MWPM uses correlated graph decompositions for faults affecting more than two
checks. For non-graphlike models with nonnegative merged edge weights, an unambiguous
original single-fault syndrome supplies its calibrated logical parity before projected
matching is used for other syndromes. Models with negative weights always use matching,
including empty syndromes.
In graph-like models each fault fires at most one matching edge per detector family. With
nonnegative merged weights, MWPM first matches a syndrome with equal weights on the edges that
can occur. If every family uses at most (d-1)/2 edges, where d is the shortest logical loop of
those edges, that correction is returned, so up to (d-1)/2 faults are always corrected. Other
syndromes use correlated two-pass matching, whose weight rewrites keep each edge's sign.
The single-fault consistency step supplies logical readout parity; general syndromes
still use projected matching. For ideal Pauli readout, calibration and both decoders
share terminal CSS recovery, with MWPM predicting residual logical parity.
Calibration uses the same preparation and readout context as execution, including noisy preparation.
Native sampled code-capacity readout applies physical corrections before residual Hamming recovery;
ideal native observables use terminal CSS recovery. Surface fidelity uses explicit
preparation axes and a physically encoded ideal inverse, omitting inverse identity gates.

Encodings that assemble complementary ideal-memory probes join them by physical fault and complete detector pattern. Probe-local branch numbers are excluded from the join. Inconsistent or ambiguous probe distributions are rejected. Cached matching columns are checked against the current assembled outcomes before reuse; stale topology is rebuilt from those outcomes.

**Extensibility**: Implement new decoders by inheriting from `DecoderBase` and providing:
- Decoder graph construction
- Syndrome decoding logic
- Error correction output

### 5. Simulator System (`src/Simulation/Simulator/`)

The simulator system provides four selectable quantum state representations:

- **`SimulatorBase`**: Shared simulator interface
- **`StateVector`**: Dense pure-state simulation with direct unitary evolution and physical Kraus trajectories for general trace-preserving noise
- **`FrameFactoredStateVector`**: Exact pure-state trajectories using a Clifford frame and a dynamically sized active vector; useful when non-Clifford effects occupy few virtual coordinates
- **`DensityMatrix`**: Dense mixed-state simulation supporting general Kraus channels
- **`StabilizerState`**: Efficient stabilizer simulation suitable for larger Clifford circuits
- **`PauliFrame`**: Internal Pauli-frame tracking helper; it is not a `Simulators` configuration identifier
- All backends implement the shared supported Clifford-gate and measurement interface

Simulators accept readable circuit layouts and reusable prepared circuits. Encodings
retain prepared instructions across trials to reduce repeated gate and target preparation.

Select `Simulators = FrameFactoredStateVector` to use the same direct-channel workflow
without allocating amplitudes for every physical qubit. General Kraus operators are
expanded coherently without Pauli twirling. Memory scales exponentially with peak active width,
which measurements can reduce but general noise can grow to the full register size.

In the low-level simulator API, batched gate and reset targets are ordered occurrences.
Repeated targets and overlapping pairs execute sequentially; disjoint batches retain
their fast path. Two-qubit occurrences require distinct targets and complete pairs.
Configured circuit cycles require disjoint targets, checked during file loading and
noise localization.
Operation tokens within each cycle and emitted idle-noise locations have stable
ordering, preserving fault-location identities and seeded gate traversal after reload.

#### C++ extension interfaces

Unordered containers keyed by coordinates, Pauli operators or Pauli eigenstates
use `ProjectHash<Key>` explicitly, for example
`std::unordered_map<QubitCoordinates, Value, ProjectHash<QubitCoordinates>>`.
Custom encodings, decoders and simulator callers must use the same container types
in overridden signatures. Compound standard-library keys are not specialized in
`std::hash`. Code-distance queries use `GetCodeDistances()`; callers derive
correctable-fault counts separately from code distance.

## 🚀 Getting Started

### Installation

On macOS, first install Apple's command line tools (`xcode-select --install`) and
[Homebrew](https://brew.sh). Then, on macOS or Linux, from the FaultSim checkout:

```bash
scripts/install-deps.sh
cmake -S . -B build -G Ninja
cmake --build build
```

1. `scripts/install-deps.sh` installs the system packages with Homebrew, apt (Debian, Ubuntu),
   dnf (Fedora), pacman (Arch) or zypper (openSUSE). It asks for your password to install them.
   On Fedora and openSUSE it also adds the RPM Fusion or Packman repository, whose FFmpeg can encode
   the topology videos. Add `--print` to see the commands without running them, or `--docs` to add
   Doxygen and Graphviz.
2. The first `cmake` downloads the remaining C++ dependencies at fixed versions and builds SoPlex
   for SCIP, which takes a few minutes. Later runs reuse them.
3. `cmake --build` writes `./FaultSim`. Ninja starts only as many compiles as the computer's
   memory allows, so no `-j` is needed. With another generator, give a job count such as `-j 4`;
   a bare `-j` starts every compile at once and runs out of memory.

#### Without root (for example on a cluster)

On Linux (x86-64 or ARM64) without root, `--prefix` installs everything into one folder you own. It needs only
`curl`, `tar` and `bzip2` on the system.

```bash
scripts/install-deps.sh --prefix ./deps
source ./deps/env.sh
cmake -S . -B build -G Ninja
cmake --build build
```

1. The script downloads micromamba into `deps/bin` and installs GCC, CMake, Ninja and the libraries listed below
   from conda-forge into `deps/env`. It then installs TeX Live's basic scheme and the circuit-diagram packages into
   `deps/texlive`. The folder takes about 4.5 GB. Running the script again updates it.
2. `env.sh` puts the folder's compiler and tools first on the `PATH` and points CMake at its libraries. Source it
   before building, and before running FaultSim so that it finds `pdflatex` and `ffmpeg`.

| Requirement | Minimum | Tested |
| --- | --- | --- |
| Compiler | GCC 12, or Clang 18 with libstdc++ | GCC 12.4 to 16.2, Clang 18 |
| CMake | 3.28 | 3.28 to 4.4 |
| System | macOS with Homebrew; Ubuntu 24.04, Debian 13, Fedora 45, Arch, openSUSE Tumbleweed; other Linux (x86-64, ARM64) without root through `--prefix` | the same |

FaultSim's trials, collation and rendering use the C++ standard parallel algorithms, which GCC's
library runs on TBB across all cores. Apple's compiler is not supported: its library runs loops of
fewer than 512 elements on one thread. On macOS, `cmake` therefore uses the newest Homebrew GCC
automatically. The first `cmake` also checks that a 256-element parallel loop really runs on several
threads, and stops with an explanation if it does not (for example, GCC without TBB). To choose a
compiler yourself, set `CC` and `CXX` or pass `-DCMAKE_C_COMPILER` and `-DCMAKE_CXX_COMPILER`.

The script installs these system packages, which a manual installation also needs:

- **Compiler and libraries:** GCC (macOS: Homebrew `gcc`), TBB, Eigen, COIN-OR CLP and CoinUtils,
  NLopt, GLPK, zstd, Cairo, Pango, Poppler GLib, libpng, Boost, GMP and MPFR.
- **Circuit diagrams:** `pdflatex` with the `standalone`, `tikz` (pgf), `quantikz`, `amsmath`
  and `xcolor` packages, the packages `quantikz` loads (`xargs`, `xstring`, `xparse`, `mathtools`,
  `environ` and `tikz-cd`), and the Type 1 Computer Modern fonts (`amsfonts`).
- **Plot tests:** a system `gnuplot`. FaultSim draws with its own renderer (below), but some tests skip
  their plotting checks when no `gnuplot` is on the `PATH`.
- **Topology videos:** FFmpeg with the `libx264` encoder. Fedora's and openSUSE's own FFmpeg
  lacks it, so the script installs FFmpeg from RPM Fusion (Fedora) or Packman (openSUSE).

CMake downloads and builds argparse, inipp, nlohmann-json, ALGLIB, SCS, SoPlex, SCIP, QuEST,
PyMatching, Stim and GoogleTest. It also builds a private GNUplot renderer in `build/renderer/`
that writes lossless PNGs faster (larger files, identical pixels); a system GNUplot is left untouched.

With Doxygen and Graphviz installed, `cmake --build build --target docs` generates HTML and
LaTeX sources. Compiling the PDF manual is a separate `make -C docs/latex` step that needs
`xelatex` and `makeindex`.

In-source builds are rejected. Single-configuration builds default to `Release` only
when no build type was selected; `-DCMAKE_BUILD_TYPE=Debug` is respected. The `clear`
target invokes the generated build system's `clean` target: it removes build products,
not source files, configuration, resources, simulation data, or generated documentation.

### Testing

Build and run the tests:

```bash
cmake --build build --target tests
ctest --test-dir build --output-on-failure
```

CTest labels separate `unit`, `integration`, and `performance` suites. For example,
`ctest --test-dir build -L integration --output-on-failure` runs the cross-subsystem
checks. Each registered test belongs to one category; shared filesystem fixtures
are serialized even when CTest itself runs in parallel. The performance-summary
plot runs after the benchmarks that supply its data.

To run the test binary directly, use the build directory as the working directory:

```bash
(cd build && ./FaultSimTests)
```

Release test translation units retain optimization but disable fast-math assumptions
so NaN/infinity assertions and independent numerical references remain reliable.
Production numerical-validation, fitting, localization coverage and selected
rendering/decoding translation units also preserve strict floating-point checks;
other Release code retains fast-math. In particular, coverage searches must retain
their infinity-sentinel checks before refining finite reference intervals.
Stabilizer gate-equivalence tests use a test-only exact commuting-projector overlap,
not the former approximate canonical-generator-row comparison.
Identifier-parsing benchmarks are consolidated with circuit-generation performance
tests. They check returned values and record elapsed time, without hardware-specific
pass/fail deadlines; malformed-input and parsing-contract tests remain unit tests.

The optional composition comparison covers one- and two-qubit channel sequences,
independent strengths, decomposition cost, L1 overhead, observable variance, and
neighboring-strength sample reuse:

```bash
(cd build && FAULTSIM_COMPOSITION_BENCHMARK=1 ./FaultSimTests --gtest_filter='ChannelComposition.*')
```

It writes `build/Testing/Results/channel-composition.csv`. The comparison measures
decomposition overhead. It provides no end-to-end time-to-precision guarantee.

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

# Number of encoding runs per batch; shared proposals can yield extra acceptances.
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

# CliNR/FourTwoTwo: fault configurations one run may try before its unaccepted initializations stop.
MaxAttemptsPerTrial = 100

# True requires MinFaultCount and MaxFaultCount, e.g. 1 and 50.
UseFaultCountRange = False

[DataProcessing]

# Two-sided confidence level in percent for uncertainty estimates.
ConfidenceLevel = 99

# Visible logical-metric limits; use a positive lower bound for log scale.
MinLogicalView = 1e-9
MaxLogicalView = 1.0

# Visible physical/swept-axis limits.
# Equal limits are padded for plotting a single strength; simulation limits are unchanged.
MinPhysicalView = 1e-9
MaxPhysicalView = 1e-1

# Logarithmic scales for the logical-metric and swept axes, respectively.
MetricAxisLogScale = True
SweptAxisLogScale = True

# False shows error bars; True shows shaded uncertainty bands.
# Channel-infidelity series with one x-value always use error bars so uncertainty remains visible.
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

For Bell-state experiments, set `CircuitLayouts = BellPair(Phi+)`; supported targets
are `Phi+`, `Phi-`, `Psi+`, and `Psi-`. Bare `BellPair` defaults to `Phi+`.
Omitting the observable selects fidelity. Append `|XX`, `|YY`, or `|ZZ`, for example
`BellPair(Phi+|ZZ)`, to measure target-signed projector success. This differs from raw
correlation. See the `BellPair` API documentation for readout and noise semantics.

Ordered channel composition uses alternating relative-WRST ratios and complete
child identifiers. For example,
`JointComposition(2|AmplitudeDamping|1|Unitary(Z))` applies `Unitary(Z)` first and
then `AmplitudeDamping`, with child WRST infidelities in a fixed `2:1` ratio.
The ratios do not multiply channel matrices; FaultSim calibrates their common
scale so the completed composition reaches the configured physical metric.
`JointComposition` applies the rightmost child first; `ScaledComposition` applies
the leftmost child first. Their distinct execution orders are intentional and unchanged.
These are the current channel identifiers; older identifiers are not accepted as aliases.
The previous names were `Composition` (now `JointComposition`) and
`DirectComposition` (now `ScaledComposition`).
Update saved configuration strings before reuse. Identifier-keyed cache/data paths also
use the new names; existing directories are not automatically migrated or deleted.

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
One fault is a nonidentity term of the composite decomposition. It may contain multiple
constituent channels. This adds no ideal gates or cycles. With two-qubit channels
disabled, each CNOT operand receives one composed one-qubit channel. Saved faults
identify the localized target and operation; replay also retains the trial seed.

The same channel can be selected directly:
`ScaledComposition(0.5|AmplitudeDamping|1|Depolarizing)[GateLevel]`.
Multipliers are not normalized, and child order and repetitions are preserved.
Its scalar strength is the reference child infidelity `s`; its actual composite
infidelity is computed from the resulting channel, without rescaling the children.
`GetStrength(r)` instead performs the inverse calibration for composite WRST infidelity
`r` on the initial numerically increasing strength branch. Out-of-branch requests
are rejected. The configured
physical metric supplies the child metric; an explicit `AVG|` or `WRST|` prefix
inside `ScaledComposition(...)` fixes it in the channel identifier and must match the
configured physical metric when used in localization. Only one- and two-qubit
compositions are supported by both direct QuEST backends, including Kraus trajectories in StateVector.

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

Approximation first searches for a validated reduction in conditional fault-map
negativity, then reduces support within a 5% relative allowance above that result,
capped by the exact decomposition's negativity. A zero-negativity result retains
zero negativity apart from numerical roundoff. Failed support reduction retains
the approximate incumbent; failed approximation retains the exact decomposition.
The numerical search reports a validated solution rather than a proof of global
optimality. The identity coefficient remains in `[0,1]`; its complement `gamma`
is the sampled fault probability. Exact decomposition retains the PTM-distance
gamma band. Approximate candidates are checked against that band using their
reconstructed PTM. Certified zero-negativity region candidates are reused by
identity dilution where the target checks pass, avoiding another global search.

Requested physical-metric bounds and resolution specify output points. Reference
selection also searches outside those bounds, down to `1e-9` where channel
validation permits, using every localized channel, arity, and strength multiplier.
Parameter-dependent searches use the existing stable-channel construction domain
(up to at least `0.1` WRST where physical, extended for larger requested values);
the upper endpoint backs off when decomposition cannot be validated.
Parameter-independent exact channels can cover their full physical domain. The
finite numerical search produces a validated reference set without a
global-minimality guarantee.
Stable channel regions supply reusable operation bases; the simulation reference
is the single global physical-metric value applied to the whole localized circuit.
Approximate regions have separate tolerance-specific caches. Saved reference
coverage retains overlapping validated intervals independently of target assignment.
Each reference uses its reference-calibrated decoder; rejection-imported trials
receive target configuration weights. Mass-based stratum selection includes the
fault counts required by every assigned target. Reuse requires the relevant fault-count data.

Collation caches each target/fault-count entry independently, checking exact
strengths, effective localization and source-content checksums. Existing
point models are reused when their reference data, localization and analysis
settings agree. Fault-count scaling uses a fixed reference-centered calibration
instead of the requested output grid; expanding an
output grid therefore does not change that calibration. `ForceCollation` rebuilds
point models, and the physical curve is refitted for the requested output points.

State-vector evolution applies single-operator unitary channels directly. For general channels it
samples a Kraus operator with state-dependent probability `||K_j psi||^2`, then normalizes the
selected branch. The no-jump branch is also applied: amplitude damping is not replaced by a
Pauli error or an identity operation. Trajectories have weight one; their averaged observables
reproduce the density-matrix channel up to sampling and numerical error. DensityMatrix instead
sums the Kraus branches explicitly. Direct backends do not use the stabilizer-channel approximation.
For a multi-qubit channel, the first localized physical target corresponds to the leftmost
matrix tensor factor. Both QuEST adapters convert this convention to QuEST's reversed target
significance order; native gates keep their existing explicit control/target order.
This corrects asymmetric multi-qubit channels. Swap-symmetric channel maps retain their ensemble
predictions, but individual seeded multi-Kraus trajectories can change. Regenerate affected
replay baselines. Bit-for-bit agreement with older trials is unsupported.

Use `Simulators = StateVector` or `FrameFactoredStateVector` for amplitude damping, mixtures, and direct
compositions; no trajectory flag is required. Direct runs use ordinary trials without fault-count stratification
or stabilizer rejection sampling. Saved trial seeds reproduce Kraus draws and measurements together.
The historical `ReseedMeasurementRNG` API reseeds both kinds of pure-state trajectory decisions; unitary-only
runs consume no additional random draws. Direct circuit diagrams label the applied channel without assigning a
sampled Pauli substitute or a particular Kraus index.

StateVector caches small Kraus matrices per channel strength/arity and reuses one scratch register.
At 17 qubits, the state and scratch amplitudes together require about 4 MiB, compared with 256 GiB
for one dense double-precision density matrix; ideal-state copies and other working storage are extra.
This reduces dense-memory requirements; rare logical errors still require many samples. Operator
completeness is checked once when the in-memory matrix cache is built. Persisted channel and trial
formats are unchanged; no cache migration or format version is introduced.
Single-operator matrices and density-matrix Kraus maps complete QuEST's lazy numerical validation
on a temporary channel-sized register before publication. Worker copies can then share the payload
without first-use validation writes; cache construction itself remains per-instance. Validation
does not consume the simulator's measurement or trajectory random stream.
Approximate channel distributions use unversioned, tolerance-specific cache directories.
Older `V1` subdirectories are not read or migrated; missing entries are regenerated
when requested. No raw trial data needs to be removed for this path change.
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
For rejecting constituents (CliNR and FourTwoTwo), collation fits proposal acceptance as
`c + (1-c) exp(-(k/scale)^shape)`, with `c` in `[1e-12,1]` fitted on a log scale, positive scale,
and shape in `[0.1,5]`. Zero-fault acceptance is one. Accepted/attempted
counts determine a deterministic multistart likelihood fit whose starting floors run from the smallest
observed rate to half the pooled rate: acceptance can fall by orders of magnitude over a few faults, and
a floor started above that tail traps the fit. The same model applies to all channels and subcircuit counts. All-accepted or all-rejected observations
use constant limiting predictors for positive fault counts. The floor is fitted,
not fixed to `2^-R`.
Sparse observations may not identify the floor, and nonmonotone reset-channel tails
are an acknowledged model limitation. No acceptance-model uncertainty is propagated;
logical-fidelity fit uncertainty remains unchanged.

Every run carries a weight `w` and a sample fidelity `f`; `1_A` indicates acceptance. Stochastic
stabilizer noise gives `w = 1`; non-stabilizer channels such as amplitude damping and coherent
rotations give signed, non-unit `w`. Rejecting encodings (CliNR, FourTwoTwo) condition the
projection on the signed accepted mass `E[w*1_A | K=k] = P(A|k) E[w | A, K=k]`, not on the
acceptance probability `P(A|k)` alone; the two agree when `w = 1`. Collation projects the fitted
conditional fidelity `F(k) = E[w*1_A*f | K=k] / E[w*1_A | K=k]` with
`P(k|A) = P(k) E[w*1_A | K=k] / sum_j P(j) E[w*1_A | K=j]`, giving
`sum_k P(k) E[w*1_A*f | K=k] / sum_k P(k) E[w*1_A | K=k]`. The denormalized mean accepted weight
`E[w | A, K=k]` is taken from strata whose signed weight sum is resolved: with stored weights
bounded by one, `|sum w|` must exceed the two-sided normal half-width
`z*sqrt(N - (sum w)^2/N)` over `N` accepted trials. Other fault counts reuse the nearest
resolved stratum below them, or one below the first; holding the last value through the
unsampled tail is a boundary convention. With `w = 1` this leaves `P(A|k)` and the previous
projection unchanged. `P(A|k)` remains the acceptance diagnostic and the FourTwoTwo objective
weight. Signed `P(k|A)` entries can be negative and are retained; a nonpositive total signed
mass is an error. IS and RIS strata average `w*f` over accepted trials and therefore estimate
`E[w*1_A*f | K=k] / P(A|k)`; they equal `F(k)` only when `w = 1`, so NIS is the consistent
estimator for rejecting strata under non-stabilizer noise.

`FourTwoTwoCode(r)` maps each circuit wire to one six-qubit block: four data qubits
plus two reusable ancillas. The first internal logical qubit stores the input;
the second is a gauge/spectator and is excluded from logical fidelity. This is
not the earlier two-replica success criterion. Pauli operations address the data
logical qubit. Inter-block CNOT is transversal; the accompanying gauge CNOT is
harmless. Logical H and S use protected fixed-angle rotation gadgets expanded
into existing Clifford primitives (Gerhard--Brun, arXiv:2408.14828v4, Figures
4(a)/5(a) and Table I). There are no new simulator gate labels or atomic UZZ/UXX
noise assumptions. Both ancillas finish each gadget with separate positive-outcome
checks before reuse. Periodic XXXX/ZZZZ checks run sequentially with the other
ancilla flagging hook errors.

The positive integer `r` sets the number of complete
XXXX/ZZZZ round pairs after each eligible encoded single-/two-qubit operation on
its touched blocks; it is not a total round budget for the circuit. Measurement,
reset, and cycle-zero noisy initialization do not append these periodic rounds.
Bare `FourTwoTwoCode` defaults to and canonicalizes as `FourTwoTwoCode(2)`.
Localizations requiring fault tolerance use `r` noisy repetitions; CodeCapacity
omits periodic noisy rounds. Mandatory gadget/preparation checks are not disabled
when periodic noisy syndrome rounds are omitted. Every complete attempt still ends
with one additional ideal XXXX/ZZZZ round, independent of `r`, which can trigger a
restart. Final ideal checks condition the accepted ensemble; gauge errors alone
are not logical failures. Different round counts have distinct canonical result/cache
identifiers; no older identifier conversion or cache versioning is provided.

Existing replicated-block raw trials are scientifically incompatible with this
data-plus-gauge definition: keep them separate and simulate new data. Regenerate
affected derived encoding/decoder artifacts; no legacy-format conversion is supplied.

FourTwoTwo acceptance uses the same fitted model. On measured FourTwoTwo strata it predicts held-out
fault counts better than interpolating the measured rates, and past the last sampled fault count it
follows the fitted decay and floor instead of holding the last rate. Zero-attempt strata are omitted.
At least one positive-fault observation with positive attempts is required. No acceptance-model
uncertainty is propagated.
Rejection-enabled fault-count views also write `*_AcceptanceProbability` figures
with separate `P(k)` and predicted `P(A|k)` bar panels and sampled acceptance points.
Collation persists their full-support tables; visualization reads those tables.
Acceptance accounting requires finite, nonnegative counts with total attempts at least
equal to accepted trials. Inconsistent counts cause a collation error; acceptance
probability remains undefined. Zero accepted trials with positive attempts are valid zero-acceptance
observations; zero attempts and zero accepted trials provide no acceptance observation.
Fault-count composites are emitted only for complete constituent groups with identical
sampled grids, full probability supports and matching P(k). Rejecting groups must also
agree on P(A|k) and conditioning. Only linear averages are eligible; incompatible groups
retain their concrete circuit/encoding plots, including every component observation.
The displayed k interval never affects eligibility. Main physical-metric comparisons
continue to aggregate their separately collated constituent results as before.
The fault-count product layout now includes these diagnostic tables. Regenerate old
collation products using `ForceCollation = True`; no format migration or compatibility
reader is provided, and raw simulation records do not need regeneration.
Related fault-count plots share one
gnuplot session per strength; independent sessions run in parallel. Small sweeps retain
per-plot jobs to avoid reducing parallelism. Each plot resets its
state and closes its output. Setup, probability retrieval, preparation and rendering times
are reported separately. Fault-count input preparation runs in parallel across distinct
strength directories and uses the saved probability tables. Channel-infidelity comparison plots also render in parallel,
after their input files have been prepared.

Combined metric plots keep configured comparisons together. The noise channel
(including channel parameters, excluding localization) and simulator select the base color.
Surface-code distances use light-to-dark shades with a shared marker and pattern;
other encoding parameters retain distinct strategy identities. Encoding strategies
select marker shapes. StateVector and DensityMatrix use open counterparts of the
StabilizerState markers. Line patterns distinguish strategy/localization
combinations, with additional distinctions for decoder and estimator comparisons.
Changing only simulator preserves the line pattern.
Sorted configured identities make styles independent of registration order and
missing data within a comparison. Individual plots reuse the same mapping.
Markers identify collated evaluation points or measured fault strata, never the
dense fitted curve, including single-estimator plots and shaded uncertainty plots.

Long figure headings wrap automatically at field separators or spaces, using the
configured plot width and font size. Existing line breaks are preserved.
Legends with more than twelve entries move below the plot in two columns;
PNG and SVG figures gain vertical space to keep the graph readable.
For log–log channel-infidelity plots, set both `MetricAxisLogScale` and
`SweptAxisLogScale` to `True`, with positive `MinLogicalView` and
`MinPhysicalView`; these limits affect only the display. Zero estimates remain unchanged.

`ClearCache = True` clears only regenerable derived caches. `ClearData` accepts exact-case module,
submodule, or full identifier targets such as `Data`, `Random`, `CliNR`, or `Nonunitary(2|0)`;
it explicitly clears persisted data/resource artifacts that define a run.

Clearing a weighted `Nonunitary` or `NonunitaryWithFixedRatios` variant preserves its
shared seed. Explicitly clearing the base identifier clears the seed and dependent
variant caches; unrelated ensembles retain their seeds. Dependent localization fault
distributions, reference coverage and grouped-sampling caches are cleared together.
File-backed configurations record their channel dependencies in `ChannelDependencies.json`.
This cleanup preserves simulation records and unrelated localization caches.

CliNR check-cache files store the exact signed generating basis alongside the selected
checks. A changed circuit basis, malformed payload, or incompatible older cache causes
regeneration; no cache-format version or backward reader is maintained. Saved replay
checks remain self-contained. Binary readers bound declared allocation sizes by the
available payload and reject overflowing compact integers. Failed cache removals are
reported and remain retryable; successful invalidation is recorded only after removal.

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

#### Spacetime output

For surface-code contexts, conceptual circuit export also writes `spacetime.pdf`,
`spacetime.png` and `spacetime.usda`. These are generated during visualization,
alongside `circuit.pdf` during visualization. There is no separate spacetime
configuration switch. For example, retain the original experiment settings and use:

```ini
[DataProcessing]
Simulate = False
Collate = False
Visualize = True
SweepFactors = CircuitDiagrams(1)
DataDirectory = Data/
ResultsDirectory = Results/
```

This configured workflow requires eligible saved trial records and their replay
setup. A context with no selected records is skipped, including its conceptual
and spacetime exports; `CircuitDiagrams(0)` disables the entire sweep. If no context
has eligible records, the sweep reports an error. The lower-level
`RenderConceptualCircuit` and `RenderCircuitSpacetime` APIs can render an already
constructed description without saved trials.

The shared conceptual outputs are stored at:

```text
<ResultsDirectory>/Visualizations/CircuitDiagrams/<experiment>/<invocation>/Conceptual/
  circuit.tex
  circuit.pdf
  spacetime.pdf
  spacetime.png
  spacetime.usda
```

`<experiment>` is the filesystem-safe circuit/encoding/noise-cache-identifier/
physical-metric/`NoisePlacement`/placement/simulator/decoder hierarchy.
`<invocation>` is a numeric identifier for the visualization run. Relative directory
settings resolve from the program's working directory. One shared export per
context and invocation avoids duplicating geometry for every strength or fault count.
Encodings without spacetime geometry still produce their ordinary circuit diagram.
The spacetime PDF, PNG and USDA formats are fixed, independently of `PlotExtension`.

All three spacetime formats use the same triangulated geometry. USDA export needs
no additional library, converter or external textures; supported macOS versions
can open the model in Preview. The figure headings and model metadata identify
the encoding, circuit, noise scheme, placement and ideal/noisy endpoint policies.

- Red X and blue Z sheets identify absorbed detection-event parity independently of the adjacent
  check's Pauli letter. Magenta tubes follow twist paths and X/Z sheet junctions;
  yellow sheets mark H domain walls.
- Ideal preparation/readout faces are translucent, including analytical readout
  without a terminal physical measurement. The memory body is solid even under
  code-capacity noise, whose syndrome gates are ideal. Rounded twist tubes stay
  opaque so translucent faces reveal them; opaque surfaces still occlude them.
- Preparation/readout caps follow the resolved states and observables. Partial
  observations cap only their support. A gray cap denotes a joint fidelity
  projector with mixed local axes. Its local factors are measured jointly.
- Ideal Y endpoints use diagonal twist pairing, a half-domain-wall and a mixed
  X/Z cap within the recorded ideal interval. This depicts projector topology without an
  additional noisy surgery schedule. Ideal Y preparation includes a stabilizer
  projection and logical-Y projection; idle-memory Pauli readout has one ideal
  syndrome round. Their different gate-layer depths are not different numbers of
  repeated noisy extraction rounds.
- Edge dimensions use `d` spatially and `d` reference rounds temporally. One
  reference round is eight physical cycles; a six-cycle surgery round occupies
  `6/8` reference rounds. Total height includes ideal endpoints.

The view summarizes compiled stages; individual detector trajectories are omitted.
Spatial walls use genuine cutaway windows with equal-width borders in normalized
model coordinates; narrow faces, temporal caps and domain walls remain solid.
Omitted microscopic corner sites are shown as ordinary corners. Sloped sheets
connect physical transfers to their stationary holds, without changing their
timing. Intersecting triangles are split and depth-ordered for vector export.
The ordinary wire diagram remains available for individual physical operations.

#### Saved-trial output and replay

Each saved attempt contains a 64-bit seed and, for sampled-fault runs, its fault configuration.
The resolved circuit, observable order, and CliNR checks are stored in
`Data/<experiment>/ReplaySetup/`. Replay restores this setup and reproduces the attempt
without retrying rejected outcomes. Use the original backend and numerical environment
for reproducible replay.

Ideal preparations are constructed in canonical initialization order. Steane's
ideal projection uses a fixed preparation seed so reloading also reproduces its
measurement history and cycle offsets; noisy trials keep their independent saved seeds.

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
MWPM single-fault lifts and the equal-weight graph are rebuilt only if their active fault support changes.
Fault calibration and MWPM topology reuse validate the circuit layouts, the preparation of
the calibrated state, ordered localized sites, placement and operation support, and MWPM
topology must also cover every registered detector. Other states' preparations and detectors
bound during training do not invalidate calibration, so a state's sampling and collation
experiments share one saved setup. Probability-only weight changes do not invalidate
calibration. Replay still rejects saved-contribution mismatches.
Context preparation precedes the parallel rendering loop, leaving workers available for
parallel decoder construction. Validated MWPM topology can be reused without regenerating
fault outcomes when its model identity and file checksum match, and workers that need the
same missing topology wait for one build.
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
Long generated wire paths are scanned directly, avoiding whole-page regular-expression
matching; unsupported commands still use the TeX fallback.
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
input preparation and excluded from producer registration.
Animation transport timings separate input preparation, feeding (including backpressure),
and remaining encoder completion; they do not identify pure codec CPU time.
Each stratum is submitted after replay validation, reusing the invocation's artwork caches.
TeX layout runs in the PDF branch without holding up topology or decoding plots.
A bundle is counted only after its PDF, static plots and all MP4s have succeeded.

- **Circuit diagrams:** TeX/PDF with dashed ideal operations, red fault enclosures,
  and signed outcomes/probabilities for explicit measurements.
- **Topology:** Steane's triangular layout and surface-code plaquettes, with blue X
  and yellow Z checks. Reused Steane ancilla positions are schematic; movement introduces no physical SWAPs.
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
  pixel strips, converting rows on demand to avoid a second mapped RGBA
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
  and released after their last use.
  Scratch is removed on normal completion and exception unwinding; cleanup failures are reported.
  A forcibly terminated process can leave its own scratch directory for later manual removal.
  Never remove scratch belonging to an active process. Final outputs, shared manifest layers,
  replay sources and data remain in their configured directories. Destination-side `.part`
  files are short-lived intermediates for atomic publication.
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
  Open gray endpoints mark matching-graph boundaries; physical code boundaries are separate.
  Returned labels encode logical readout parity; applying them introduces no physical correction gates.
  For ideal, nonempty Pauli readout, Native and MWPM share exact terminal CSS recovery.
  MWPM applies residual logical parity calibrated after that recovery; terminal calibration
  checks do not add matching detectors.
- **Native Steane decoding:** Measured syndrome histories and, for analytical recovery,
  terminal marginal probabilities. These are computed analytically and provide no joint distribution.
  Production fidelity readout uses sampled registers, so its view shows the syndrome-lookup
  prediction.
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

Direct Memory aggregates propagate verified shared-run covariance across preparation
and measurement contexts. Unpaired historical data and fitted component curves use a
Cauchy-Schwarz variance bound, recorded in `Component_Uncertainty.json`. Worst-state
uncertainty is conditional on the selected state and its fixed Pauli decomposition.

Each reference dataset uses a decoder calibrated at that reference noise parameter.
Reusing its trials at a target parameter keeps the saved configuration expectations fixed,
while applying target configuration probabilities and target signed importance weights.
The resulting estimate evaluates the assigned reference-calibrated decoder under the target
noise model. Changing the assigned reference can also change the decoder calibration.

Reference selection evaluates the minimum acceptance criterion at the target's most probable
eligible fault count. Acceptance can differ at other fault counts. Import uses a separate
rejection bound for each processed stratum; statistical confidence levels affect uncertainty
estimates while preserving target-distribution membership.

Within one collation run, parent configurations reuse shared concrete results only
while the expected files exist and analysis settings and input-file metadata still
match. These checks precede experiment construction. With
`ForceCollation = True`, each concrete result is regenerated on its first use, then
reused while fresh; each parent's aggregation is still performed. This reuse does
not carry over to a new invocation or different analysis settings.
Input freshness uses paths, sizes and modification times;
same-size edits preserving timestamps are not detected. Resource-directory paths
are included in the settings, but resource-file contents are not snapshotted.

Numerical fidelity models and their parameter sampling are declared in
`Numerics/FidelityFitting.hpp` and implemented in its corresponding source file.
`ExperimentHelpers` owns trial persistence, estimator accumulation and adaptive-stratum
helpers; moving the numerical implementation does not change its fitting policies.

**Bounded stretched model (None, CliNR, Repetition, Steane, Surface).** These encodings fit
`F(k) = F0` for `k <= m`, else `L + (F0-L)*exp(-((k-m)/lambda)^beta)`, held in `[0,1]`, with `L = 0.5`
for memories and `L = 0` for None/CliNR (`GetBoundedStretchedFidelityPredictor`). It is the procedure
validated against direct FrameFactoredStateVector/StateVector simulations:

- `m = max(ceil((t_eff+1)/alpha - 0.05) - 1, m_exact)` and `t_eff = max(t, m_exact)`, where `m_exact`
  is the largest `k` whose strata `1..k` each have at least 256 runs with every accepted value at `F0`.
  Without a stratum beyond `m`, the stated `t` is kept and exact strata stay at `F0`.
- Unitary-like scaling (`m > t_eff >= 1`): `beta` in `[t_eff+1, t_eff+2]` and peak slope at most
  `1/(kappa*m)`, with `kappa = 6` for diagonal (Z-only) fault maps and `12` otherwise. The fit uses
  the cap rate `lambda = kappa*m*h(beta)` unless a free rate lowers the chi-square of the fitted rows
  by more than 3.84 (likelihood ratio, 95%), i.e. unless the data resolve a slower decay. Its draws average the
  cap's scale over `kappa/2` to `2*kappa`, and the reported value is their median: the nominal fit sits at the
  assumed cap. The model check below does not replace it, because its signed strata beyond `m` cancel and stay
  unresolved, and the cap is the structure validated against direct simulation. Other fits allow any
  `beta >= 0.1`: circuits whose locations differ in how much damage a fault does decay more slowly than
  exponentially (`beta < 1`).
- When every measured stratum, including the fully faulted one (`k = N`), is exactly `F0`, the curve is `F0` at
  every `k`: a non-increasing `F(k)` admits no other curve.
- Protected strata `k <= m` (guaranteed correctable faults, the shift the weak-noise exponent implies, and the
  exact prefix) are `F0` exactly, with zero variance, in the curve and in every draw.
- Objective: `P(k)/sum P` weighted squared residuals over `max(variance, 1/n_k^2)` for `k > m`, with
  unclipped (signed) means and a `1e-4` ridge on the free parameters.
- Model check (fits that are not unitary-like):
  1. Each measured stratum `k > m` stands for the P(k) mass of the fault counts nearest to it (ties to the lower
     stratum), so a stratum outside the strength's P(k) support, such as the `k = N` endpoint, stands for almost none.
  2. A stratum disagrees with the fitted curve when it misses it by more than `z` of its standard errors (`z` the
     two-sided quantile at the confidence level, with the tail probability divided over the tested strata).
  3. The curve is contradicted when the disagreements, weighted by the mass each stratum stands for, move the
     logical fidelity by more than the confidence quantile times its standard error from the measured strata. A
     disagreement that cannot change the prediction does not count.

  A contradicted curve comes from the strata instead: `F0` on the protected range, the closest non-increasing
  values to the strata (clipped to `[0, F0]`, least squares weighted by each stratum's mass over its variance),
  joined by a monotone cubic and held beyond the last. Its draws resample the strata within their errors and refit
  them non-increasing; strata between two sampled counts take one shared value between those two (beyond the last,
  between the last and the model tail `L`, or the last when `L` is not below it), so every draw is monotone.
  Collation prints `<estimator>: measured strata contradict the bounded fault-count model for <circuit> at
  <strengths>; those points use the measured strata with the band the data allow.`
- Strata pooled across strengths (memories and other encodings without rejection, not FourTwoTwo): `F(k)` is the
  same at every strength for stochastic noise and changes little for signed noise, so
  1. each sampled data set counts once: strengths that reuse one data set keep its lowest-variance estimate per
     `k`, and independent data sets are pooled by inverse variance;
  2. one curve is fitted to the pooled strata, each weighted by the `P(k)` mass summed over every strength, and is
     used at every strength, so each draw is one curve shared by all strengths and the band is consistent from one
     strength to the next. An assumed endpoint leaves the pool when `L > 0`.
- Uncertainty: 200 parameter draws from the fit's likelihood restricted to the parameter bounds, times the Jeffreys
  prior `sqrt(det I)` from the fit's Fisher information `I`. The reported value is the nominal fit (the draws' median
  for unitary-like fits); bands are the quantiles of those draws, projected through P(k) and widened only to contain
  the reported value. The prior gives no weight to parameters the strata cannot tell apart (decays so
  slow that every fitted stratum stays at `F0`), so a band shows what the data constrain rather than how much of the
  allowed range is unconstrained. The draws come from a grid over every region within `exp(-20)` of the maximum plus a grid of the
  best fit +/- 8 standard deviations (from the likelihood curvature), so a sharp peak is resolved around the fit.
  Every draw is monotone in `k`. Where the data do not constrain a parameter, its draws spread over its allowed
  range. Composite memory bands (`Memory(AVG)`, `Memory(WRST)`)
  combine the component draws draw by draw (stored as line 3 of each `<estimator>_Point.txt`). Draws are seeded
  from the fit inputs, so components with identical strata (memory states simulated from the same fault samples,
  such as +X and -X) get identical draws and count as one measurement in the composite band.
- `alpha` is the structural weak-noise exponent: the log-log slope of E[K] against channel infidelity,
  computed once per collation from fault distributions at 1e-7, 1e-6 and 1e-5.
- Endpoints: an assumed (undefined) endpoint is represented by the tail, with no synthetic row;
  measured endpoint rows are kept with their variances.
- CliNR projects with the signed accepted mass `P(k)E[w 1_A|K=k]`; FourTwoTwo keeps its protected model
  and proposal acceptance law (below).

An endpoint whose nonconstant accepted trials have signed importance weights summing exactly to zero has an
undefined normalized estimate. Unless every retained expectation is identical (then that common value is used),
collation treats it as assumed: the tail in the bounded model, 0.5 in the protected model. It records this decision
and omits the undefined observation from the exact-data table; raw trial data are retained. No neighbouring-point
rule or near-zero threshold is used, and the assumed value's uncertainty is not propagated.

FourTwoTwo instead uses a two-parameter **protected robust decay**. Its audited
restart gadget protects one circuit fault conditional on acceptance (`t=1`); the
advertised code distances remain two. This is an effective estimator model, not
a claim that direct StateVector/DensityMatrix runs measure a physical fault-count curve.
For `k<=t`, fidelity is ideal. Otherwise, with `q=t+1`, fault-probability exponent
`alpha`, and unconditional density `pi=E[K]/Kmax`, the model is

```
d = max(0, q/alpha - k)
h = ((k-t)/lambda)^beta * min(1, pi/0.3)^d
F = L + (Fideal-L)*exp(-h)
```

The full circuit location count defines `Kmax`, never the largest sampled stratum.
Raw distributions supply density and scaling before acceptance conditioning. A
single-strength fit estimates otherwise unknown scaling from that strength and a
ten-times weaker raw distribution. No extra simulation is performed. Zero density
is ideal. Each strength has its own fit; projection still uses the signed-mass `P(k|A)`.
A selected, resolved endpoint **equal to zero** gives `L=0`; otherwise `L=0.5`
(bounded by `Fideal` for nonstandard observables). An undefined or missing endpoint
does not establish zero. The asymptote is never inserted as a synthetic observation.
In particular, a sparse endpoint at one does not declare the entire curve invariant.

The shared objective is `sum w*5*log(1+z^2/4)` with standardized estimator residual
`z` and `w=0.1+0.9*Q(k)/mean_observed(Q(k))`, where `Q(k)` is the nonnegative
proposal-acceptance law `P(k)P(A|k)/sum P(k)P(A|k)`. Without supplied positive
objective weights it uses uniform influence. Finite estimator means outside
`[0,1]` remain observations; zero empirical variance remains zero in saved data,
using only the existing `FitVarianceFloor=1e-10` inside the objective. No minimum
accepted-count filter is added. All channels share `log(lambda)` bounds `[-5,10]`,
`beta` bounds `[0.25,4]`, and quadratic penalties centered on
`log(2*(m_scaled+1))` and `1.5`, with scales `1.5` and `0.75` respectively.
Here `m_scaled=max(t,ceil(q/alpha-1e-3)-1)`; the small order tolerance avoids
near-integer numerical jumps and does not extend the exactly ideal prefix.

Protected-model bands integrate `exp(-objective/2)` over the bounded parameter
region, including those penalties, with area-weighted two-dimensional quadrature.
Global and mode-centered grids are refined until evaluated fidelity means and
interval endpoints differ by less than 0.005; failure is reported, never replaced
by a zero-width band. Paired parameter draws preserve cross-k dependence. These
are **model-conditional likelihood/penalty intervals**. They lack calibrated frequentist
coverage or uncertainty over model selection, protection assumptions, acceptance
prediction, or the fitted common constants. They are not the earlier external
block-bootstrap bands. The 0.5-tail model cannot represent accepted logical
infidelity above 0.5; coherent and mixed-noise reference discrepancies can remain.
Other encoding policies are unchanged. Re-collate derived fits after changing
this model; no raw-data format or cache version is introduced.

Collation parallelizes uncertainty-curve evaluation independently
of `Parallel`, which controls only simulation workers. Visualization also always uses
parallel execution for independent rendering jobs; neither stage has a serial toggle.

Repeated channel construction reuses parsed resource indexes when their file contents
match. Avoid modifying these files externally while a run is using them.

`CurveFitting = None` disables the additional
physical-metric curve fit. Fault-count modeling during collation is unchanged.
Fits are constructed separately for constituent circuits before average or worst-case
aggregation. Bounded-model encodings without rejection share one `F(k)` curve across
physical-metric values (strata pooled across strengths, above); CliNR and FourTwoTwo
keep a separate fit at each physical-metric value.

Let `t` be the noise-aware correctable fault count and `alpha` the weighted log-log slope of expected fault count
against channel infidelity, with weights `exp(-E[k])` to emphasize the low-fault regime. Bounded-model encodings
evaluate `alpha` once at weak noise (above); FourTwoTwo uses the local slope at 0.5, 1 and 2 times each reference
strength (`Experiment::GetCollationFaultProbabilityScalingExponent`).

Here `t = floor((d-1)/2)` uses the smallest relevant error-sector distance of a
distance-preserving decoder. X/Z identify error components;
Y activates both. Independent single-wire Clifford suffixes can certify a narrower
sector from active localized channel support across the complete configured target grid.
Entangling, correlated, reset, or otherwise unsupported paths retain both sectors.
No small-probability cutoff or absence of observed detector flips establishes a guarantee.
The guarantee holds only for circuits that are fault tolerant for the noise localization. Steane memories under
`CircuitLevel` noise, for example, fail on 0.3-1.3% of single faults (the syndrome extraction is not fault tolerant),
while under `GateLevel` noise every single fault is corrected. So strata `1 <= k <= t` are always sampled, with
`QuickSimulation` too. When a sampled stratum `k <= t` has any trial off the ideal value, the circuit still corrects
most faults up to `t` but fails on a fraction of them, so the fit:
1. keeps the measured `F(1..t)` (strata below the first failing one stay exact at `F0`), drawn within their standard
   errors and kept non-increasing;
2. fits the decay beyond `t` in the code's usual shape, starting from the measured `F(t)` instead of `F0`, with its
   draws rescaled to each draw of `F(t)`.

Collation then prints `<estimator>: sampled strata at k = <k> have logical failures for <circuit>, so the
code-distance guarantee holds only below k = <k> (the circuit is not fault tolerant for this noise); those strata
are fitted as data.` An exact stratum converges in its first batch.
Reference-range planning retains the conservative code distance because it has no selected
decoder guarantee.

Adaptive interpolation retains its endpoint, doubling, bisection, and plateau search.
For rejecting encodings (CliNR, FourTwoTwo) the upper endpoint is not the fully faulted circuit, which
almost never passes the checks and carries negligible mass. The search stops at the smallest `K` with
`sum_{k>K} P(k) max|w|_k <= ConvergenceThreshold * P(0)` at every target the reference covers. Since
`P(A|0) = 1` and `P(A|k) <= 1`, this bounds the accepted share of the unsampled strata; the fits model
them. The search anchors on the model's large-fault fidelity (0 for circuits, 1/2 for memories) as an
assumed endpoint. A stratum whose attempts were all rejected measures `P(A|k)` only: it stops sampling
once the two-sided Clopper-Pearson bound `U = 1 - (alpha/2)^(1/n)` on its acceptance gives
`P(k) U <= ConvergenceThreshold * M` at every target, with `M = P(0) + sum_j P(j) s_j/n_j` over
the other measured strata, and it has no `F(k|A)` row in fits or plots.
Normal stops require four distinct observed strata beyond the structural ideal prefix;
zero empirical variance counts, and an actually sampled endpoint counts once. Synthetic
ideal points do not count; replacing a sampled endpoint by the 0.5 assumption does not
add another observation. Missing points are requested
from the lowest eligible unsampled fault count. Covariance and flat tails do not select samples.
Constant ideal curves and exhausted configured ranges may stop earlier. Noise-limited
termination requires the two highest observed interior strata to remain unresolved,
and passes through the same four-observation minimum. A noisy maximum endpoint alone
does not prevent low-k exploration. Conditional fault-count estimates use CI half-width
divided by max(abs(mean), abs(1-mean)); this denominator is between 0.5 and 1 for a physical
mean. A useful estimate near zero or one is not overridden by a fixed variance heuristic.
This measures fidelity resolution; relative precision for rare logical failures requires separate assessment.
Direct StateVector/DensityMatrix relative-precision scaling still uses the smaller
absolute mean/complement. Within a stratum, two consecutive
strongly noise-limited estimates with worsening variance stop as stalled without reaching
precision convergence. Improving uncertainty remains eligible for more batches.

Collation keeps empirical zero variances unchanged. Inside the objectives the protected model floors variances at
`FitVarianceFloor = 1e-10` and the bounded model at `1/n_k^2`; assumed endpoints contribute no empirical
information.

When every retained trial has the same expectation, NIS uses that constant with zero
empirical variance even when signed weights cancel. Empty or mixed samples do not qualify;
nonconstant zero-weight endpoints are treated as assumed endpoints (above).
Statistics store retained expectation minima and maxima as well as the eight moment/count
fields. Regenerate derived statistics and import results from saved raw trials after a
layout change; old statistics formats are not supported.

Fault-outcome caches store an explicit synthetic-event flag for decoder-only boundary
events. Boundary classification uses this flag without thresholding small probabilities, so
rare physical events retain their identity. `FaultOutcomes.bin`, its `.model` sidecar,
and dependent MWPM topology files are derived caches and can be regenerated; they are
separate from raw trial records and figures.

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
