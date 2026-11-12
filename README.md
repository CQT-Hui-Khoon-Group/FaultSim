# FaultSim: A Modular Quantum Simulation Framework

[![C++ Standard](https://img.shields.io/badge/C%2B%2B-23-blue)](https://isocpp.org/std/the-standard)

FaultSim simulates Clifford circuits under noise, with built-in quantum error-correction and error-mitigation
protocols. Circuits, encodings, noise models, decoders and simulators are separate components that a
configuration file combines, and new ones plug into the same interfaces.

## Overview

FaultSim lets researchers:
- **Simulate quantum error-correction (QEC) codes**, from repetition and Steane codes to rotated surface codes,
  and error-mitigation protocols
- **Model realistic noise** with general quantum channels, placed on the circuit by configurable localization rules
- **Compare decoders**, including minimum-weight perfect matching (MWPM)
- **Estimate logical error rates** with confidence intervals, fitted curves and plots
- **Extend the framework** with new circuits, codes, channels, decoders and simulators

## Architecture

Each subsystem is an independent module behind an abstract interface. A factory builds the configured
implementation from its identifier, such as `RotatedSurfaceCode(5)` or `Depolarizing[GateLevel]`, so one
configuration file can combine any circuit, encoding, noise model, decoder and simulator.

## Project Structure

```
FaultSim/
├── src/                          # Source code
│   ├── Main.cpp                  # Entry point
│   └── Simulation/               # Core simulation engine
│       ├── Circuit/              # Logical circuits
│       │   ├── CircuitBase.hpp   # Abstract circuit interface
│       │   ├── BellPair.hpp      # Bell-state preparation and readout
│       │   ├── Memory.hpp        # Logical memory
│       │   ├── Random.hpp        # Random Clifford circuits
│       │   ├── CliffordUnitaryCircuitGeneration.hpp  # Random Clifford unitaries
│       │   └── CircuitFile.hpp   # Circuits read from files
│       ├── Encoding/             # Error-correction and error-mitigation encodings
│       │   ├── EncodingBase.hpp  # Abstract encoding interface
│       │   ├── ErrorCorrectionCodeBase.hpp
│       │   ├── CliNR.hpp
│       │   ├── FourTwoTwoCode.hpp
│       │   ├── RepetitionCode.hpp
│       │   ├── RotatedSurfaceCode.hpp
│       │   ├── SteaneCode.hpp
│       │   └── None.hpp
│       ├── Noise/                # Noise models
│       │   ├── Channel/          # Quantum channels
│       │   └── Localization/     # Where the channels act
│       ├── Decoding/             # Decoders
│       │   ├── DecoderBase.hpp   # Abstract decoder interface
│       │   └── MWPM.hpp          # Minimum-weight perfect matching
│       ├── Simulator/            # Quantum state simulators
│       ├── Experiment/           # Sampling and stored trials
│       ├── Collation/            # Statistics and fitted curves
│       ├── Visualization/        # Plots and circuit diagrams
│       ├── Configurator/         # Configuration files and command line
│       ├── Logging/              # Logging
│       ├── Progress/             # Progress bars
│       ├── Numerics/             # Statistics and fitting
│       └── Utility/              # Shared types and helpers
├── cmake/                        # CMake support files
├── scripts/                      # Dependency installer
├── Configs/                      # Example configurations
├── Resources/                    # Generated channel, code and circuit caches
├── Data/                         # Raw simulation trials
├── Results/                      # Collated results and figures
├── tests/                        # Unit, integration and performance tests
└── docs/                         # Generated API documentation
```

## Components

### Circuits

This module defines the logical circuit an experiment runs, together with the logical states it prepares and the
observables it measures at the end. The logical error rate is measured on this circuit; an encoding then compiles
it onto physical qubits.

- **`Memory`**: prepares a logical Pauli eigenstate, idles and reads it back; `Memory(AVG)` averages over the six
  eigenstates and `Memory(WRST)` takes the worst one
- **`BellPair`**: prepares a Bell state and measures its fidelity or a Pauli correlation
- **`Random`**: random Clifford circuits, generated from their identifier, so the same identifier gives the same
  circuit on every machine
- **`CircuitFile`**: circuits read from Stim or OpenQASM (Open Quantum Assembly Language) files

### Encodings

This module protects the logical circuit. An error-correcting code spreads each logical qubit over several physical
qubits and measures checks that reveal errors; an error-detecting or error-mitigation scheme checks the computation
and restarts it when a check fails. Each encoding compiles the logical circuit into the physical circuit that the
simulator runs.

- **`None`**: runs the logical circuit directly on physical qubits, with no error correction or suppression
- **`RepetitionCode`**: the bit-flip or phase-flip repetition code, which protects against one kind of Pauli error
- **`SteaneCode`**: the [[7,1,3]] Calderbank-Shor-Steane (CSS) code, which corrects any single-qubit error
- **`RotatedSurfaceCode`**: rotated surface-code patches of odd distance, with logical Clifford gates performed by
  lattice surgery
- **`FourTwoTwoCode`**: the [[4,2,2]] error-detecting code, with weakly fault-tolerant logical gates
  [Gerhard and Brun, 2024]; a run whose checks fail is discarded and started again
- **`CliNR`**: Clifford noise reduction (CliNR) [Delfosse and Tham, 2025], an error-mitigation protocol that verifies
  subcircuits with random stabilizer measurements and restarts a run when a check fails

### Noise

A noise model pairs a channel, which says what error occurs, with a localization, which says where it acts:
`Depolarizing[GateLevel]` puts depolarizing noise on gates. Without a localization, `CircuitLevel` is used.

Channels:
- **`Depolarizing`**: Pauli noise, with optional unequal X, Y and Z rates
- **`AmplitudeDamping`**: energy relaxation
- **`Unitary`**: coherent rotation about a fixed or random axis
- **`Nonunitary`** and **`NonunitaryWithFixedRatios`**: random general channels
- **`NonunitaryWithUnitaryKraus`** and **`NonunitaryWithDilutedUnitaryKraus`**: random mixtures of unitary errors
- **`StochasticStabilizer`**: random mixtures of Clifford and reset errors
- **`Mixture`**, **`JointComposition`** and **`ScaledComposition`**: weighted mixtures and ordered compositions of
  other channels
- **`PauliTwirling`**: the Pauli-twirled version of another channel

Random channels are generated from their identifier, so `Nonunitary(2|0)` is the same channel on every machine.

Localizations:
- **`CircuitLevel`**: noise on every operation of the encoded circuit
- **`GateLevel`**: noise on gates, optionally including state preparation and measurement (SPAM)
- **`CodeCapacity`**: noise on the data qubits at the start of each encoded segment
- **`Phenomenological`**: noise only in the first circuit cycle
- **`LocalizationFile`**: noise rules for each gate type, read from a JavaScript Object Notation (JSON) file

### Decoders

This module turns the check results that an error-correcting code measures during a run into a correction, so the
logical result can be read out despite the errors that occurred.

- **`MWPM`**: minimum-weight perfect matching with PyMatching, weighted by the configured noise;
  `MWPM(UniformGeneral)` and `MWPM(UniformPauli)` weight it by uniform noise instead
- **`Native`**: the encoding's own recovery. The Steane code uses its syndrome lookup table and the repetition code
  a minimum-weight correction. `None`, and the codes that only detect errors (`FourTwoTwoCode` and `CliNR`), do no
  decoding and report their results under `Native`.

Each encoding lists the decoders it supports, and FaultSim skips any other pairing.

### Simulators

This module evolves the physical quantum state through the encoded circuit and its noise. The simulators trade
generality for speed: stabilizer simulation scales to large codes, while the dense simulators apply any channel
exactly on fewer qubits.

- **`StabilizerState`**: stabilizer simulation for large circuits; non-Clifford noise enters through quasi-probability
  decompositions into stabilizer operations [Bennink et al., 2017]
- **`StateVector`**: dense state vector, with general noise applied as Kraus trajectories
- **`FrameFactoredStateVector`**: state vector kept only over the qubits that non-Clifford effects reach, following
  the frame-factorization approach of Clifft [Chase and Labib, 2026]
- **`DensityMatrix`**: dense density matrix, with exact Kraus channels

## Getting Started

### Installation

On macOS, first install Apple's command line tools (`xcode-select --install`) and
[Homebrew](https://brew.sh). Then, on macOS or Linux, from the FaultSim checkout:

```bash
scripts/install-deps.sh
cmake -S . -B build -G Ninja
cmake --build build
```

1. `scripts/install-deps.sh` installs the system packages with Homebrew, apt (Debian, Ubuntu), dnf (Fedora),
   pacman (Arch) or zypper (openSUSE Tumbleweed), asking for your password. On other distributions it stops and
   points to `--prefix`. `--print` shows the commands without running them, and `--docs` adds the documentation
   tools.
2. The first `cmake` downloads the remaining C++ dependencies at fixed versions and builds the SoPlex
   linear-programming solver, which takes a few minutes. Later runs reuse them.
3. `cmake --build` writes `./FaultSim`.

#### Without root, or on other Linux distributions

On Linux (x86-64 or ARM64), `--prefix` installs everything into one folder you own. It needs only `curl`, `tar`
and `bzip2` on the system.

```bash
scripts/install-deps.sh --prefix ./deps
. ./deps/env.sh
cmake -S . -B build -G Ninja
cmake --build build
```

The script installs the compiler, build tools and libraries from conda-forge and a basic TeX Live into `deps/`,
about 4.5 GB. `env.sh` points the shell and CMake at that folder; load it before building, running FaultSim or
running the tests.

| Requirement | Minimum | Tested |
| --- | --- | --- |
| Compiler | GCC 12, or Clang 18 with libstdc++ | GCC 13.3 to 16.2 |
| CMake | 3.28 | 3.28 to 4.4 |
| System | macOS or Linux (x86-64, ARM64) | macOS 27, Ubuntu 24.04 and 26.04, Debian 13, Fedora 45, openSUSE Tumbleweed and Leap 16, Arch, Rocky 9, AlmaLinux 9 |

FaultSim runs its trials in parallel with the C++ standard parallel algorithms, which GCC's library spreads over
the available cores with Threading Building Blocks (TBB). Apple's compiler does not, so on macOS `cmake` selects
the newest Homebrew GCC automatically.

A manual installation needs the same packages the script installs:

- **Compiler:** GCC 12 or newer (Homebrew `gcc` on macOS)
- **Build tools:** CMake, Make, Ninja, Git and pkg-config
- **Libraries:** TBB, Eigen, CLP (COIN-OR Linear Programming) and CoinUtils from COIN-OR (Computational
  Infrastructure for Operations Research), NLopt, zstd, Cairo, Pango, Poppler GLib, libpng, Boost, GMP (GNU Multiple
  Precision Arithmetic Library) and MPFR, the GNU library for multiple-precision floating-point arithmetic with
  correct rounding
- **Circuit diagrams:** `pdflatex` with the `standalone`, `tikz` and `xcolor` packages and the `amsfonts` fonts
- **Topology videos:** FFmpeg with the `libx264` encoder

The `docs` target builds the API documentation with Doxygen. After `scripts/install-deps.sh --docs`, run `cmake`
again, then `cmake --build build --target docs`.

### Testing

The tests check each subsystem on its own and the subsystems together.

```bash
cmake --build build --target tests
ctest --test-dir build -j 6 --output-on-failure
```

`-j 6` runs six test suites at once. The tests are labeled `unit`, `integration` and `performance`
(`ctest --test-dir build -L unit` runs one label), and they write their files under `build/Testing/`. To run the
test binary directly, run it from the build folder: `(cd build && ./FaultSimTests)`.

### Usage

FaultSim runs from the command line with a configuration file, and options can switch individual stages on.

```bash
# Run with Configs/Default.ini, whose Simulate, Collate and Visualize settings are False, so nothing runs
./FaultSim

# Run a configuration
./FaultSim Configs/MyConfig.ini

# Run selected stages
./FaultSim --simulate --collate --visualize
```

### Configuration

FaultSim reads INI configuration files, and `Configs/` holds examples. A typical configuration, with a comment on
each setting, looks like this:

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

# Relative precision at which sampling stops (confidence-interval half-width or batch-to-batch change);
# 0 stops after one batch per requested stratum.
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

# True limits sampled fault counts to MinFaultCount..MaxFaultCount (defaults 1 and 100).
UseFaultCountRange = False

[DataProcessing]

# Two-sided confidence level in percent for uncertainty estimates.
ConfidenceLevel = 99

# Visible logical-metric limits; use a positive lower bound for log scale.
MinLogicalView = 1e-9
MaxLogicalView = 1.0

# x-axis limits of the channel-infidelity plots; other sweeps choose their own x range.
# Equal limits are padded for plotting a single strength; simulation limits are unchanged.
MinPhysicalView = 1e-9
MaxPhysicalView = 1e-1

# Logarithmic scales for the logical-metric and swept axes, respectively.
MetricAxisLogScale = True
SweptAxisLogScale = True

# False shows error bars; True shows shaded uncertainty bands.
# Channel-infidelity series with one x-value always use error bars so uncertainty remains visible.
DisplayShadedUncertainty = false

# Add a y=x reference line to channel-infidelity plots when True and LogicalMetric = Infidelity.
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

# Statistical estimator: NIS (normalized importance sampling), IS (importance sampling),
# or RIS (regression importance sampling).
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

# Skip zero-fault trials (only with UseFaultCountRange = True and InterpolateFaultCounts = False).
QuickSimulation = True

# Enable parallel trial execution. Collation and visualization always use parallel execution.
Parallel = True

# Upper bound on parallel trial workers; 0 uses one fewer than the cores this process may use. Each worker holds its own
# circuit and decoder copy, so a lower bound limits memory for large decoders.
MaxWorkers = 0

# True clears regenerable derived caches before running.
ClearCache = False

# Destructive clearing targets (e.g. Random or CliNR); empty preserves data.
ClearData =
```

## Results

With the `StabilizerState` simulator, FaultSim estimates the logical error separately for each number of faults and
weights each estimate by the probability of that many faults at each noise strength. It chooses which fault counts to
sample, models the ones it does not, and can reuse the samples taken at one noise strength for nearby strengths. The
model is calibrated for each encoding and noise localization, and its uncertainty bands come from sampling the
model's parameters. The other simulators sample the noisy circuit directly at each noise strength.

A run produces:
- **Raw trials** in `Data/`: accepted runs, and the rejected runs of codes that restart, each with the seed and
  faults that reproduce it
- **Collated results** in `Results/CollatedData/`: logical error rates with confidence intervals and fitted curves
- **Figures** in `Results/Visualizations/`: the logical error against noise strength, fault count (with
  `StabilizerState`) or code distance, and, with `SweepFactors = CircuitDiagrams`, circuit, topology, decoder and
  surface-code spacetime diagrams of saved trials

## Extending FaultSim

A new component inherits from its subsystem's base class and is registered with that subsystem's factory:

| New component | Base class | Factory |
| --- | --- | --- |
| Circuit | `CircuitBase` | `Circuit/Circuit.hpp` |
| Encoding | `EncodingBase` (or `ErrorCorrectionCodeBase` for a code) | `Encoding/Encoding.hpp` |
| Noise channel | `ChannelBase` | `Noise/Channel/Channel.hpp` |
| Noise localization | `LocalizationBase` | `Noise/Localization/Localization.hpp` |
| Decoder | `DecoderBase` | `Decoding/Decoding.hpp` |
| Simulator | `SimulatorBase` | `Simulator/Simulator.hpp` |

The factory headers list each registration step, and the base classes document what an implementation provides.

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) describes the code, documentation and test style and
how to submit a change.

## Acknowledgments

FaultSim builds on these libraries:

- **ALGLIB** for numerical optimization
- **Eigen3** for linear algebra
- **TBB** for parallel execution
- **PyMatching** and **Stim** for matching decoding
- **QuEST** (Quantum Exact Simulation Toolkit) for state-vector and density-matrix simulation
- **SCIP** (Solving Constraint Integer Programs), **SoPlex**, **SCS** (Splitting Conic Solver), **NLopt** and
  **COIN-OR CLP/CoinUtils** for optimization
- **GNUplot** for plotting

FaultSim is the simulator behind the work in **[Myers et al., 2025]**: M. Myers II, M. H. Teo, R. Mishra, J. H. Chai
and H. K. Ng, "Simulating general noise nearly as cheaply as Pauli noise"
([arXiv:2512.07304](https://arxiv.org/abs/2512.07304)). That paper sets out the theoretical basis of the simulator,
its efficiency and several of its uses.

This work builds on the methods of these papers:

- **[Bennink et al., 2017]** R. S. Bennink et al., "Unbiased simulation of near-Clifford quantum circuits",
  Physical Review A 95, 062337 ([arXiv:1703.00111](https://arxiv.org/abs/1703.00111)): quasi-probability sampling
  of non-Clifford noise in stabilizer simulation
- **[Chase and Labib, 2026]** B. A. Chase and F. Labib, "Clifft: Fast exact simulation of near-Clifford quantum
  circuits" ([arXiv:2604.27058](https://arxiv.org/abs/2604.27058),
  [implementation](https://github.com/unitaryfoundation/clifft)): the frame-factored state vector, which FaultSim
  implements itself without using Clifft's code
- **[Delfosse and Tham, 2025]** N. Delfosse and E. Tham, "Low-cost noise reduction for Clifford circuits", Quantum
  9, 1829 ([arXiv:2407.06583](https://arxiv.org/abs/2407.06583)): the CliNR protocol
- **[Gerhard and Brun, 2024]** C. Gerhard and T. A. Brun, "Weakly fault-tolerant computation in a quantum
  error-detecting code" ([arXiv:2408.14828](https://arxiv.org/abs/2408.14828)): the [[4,2,2]] logical gates

## Support

For questions, issues or contributions, contact:
- **Mark Myers II**: [markbmyersii@nus.edu.sg](mailto:markbmyersii@nus.edu.sg)
