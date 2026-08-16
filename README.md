# FaultSim: A Modular Quantum Simulation Framework

[![C++ Standard](https://img.shields.io/badge/C%2B%2B-23-blue)](https://isocpp.org/std/the-standard)
[![License](https://img.shields.io/badge/license-MIT-green)](https://opensource.org/license/mit)

FaultSim is a modular quantum error correction (QEC) simulation framework designed for research in fault-tolerant quantum computing. It provides a flexible architecture for simulating quantum error correction codes, noise models, and decoding algorithms with high performance and extensibility.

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
5. **Observer Pattern**: Progress tracking and logging throughout the simulation pipeline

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
│       │   └── CircuitFile.hpp   # File-backed circuit layouts
│       ├── Encoding/             # Quantum error correction codes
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
│       │   │   ├── Composition.hpp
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
│       │   └── PauliFrame.hpp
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
├── tests/                        # Unit, integration, and performance tests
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

The encoding system implements quantum error correction codes:

- **`EncodingBase`**: Abstract interface for all encoding schemes
- **`ErrorCorrectionCodeBase`**: Shared base for QEC code implementations
- **`CliNR`**: CliNR code implementation
- **`RotatedSurfaceCode`**: Rotated surface code with configurable distances
- **`SteaneCode`**: 7-qubit Steane code implementation
- **`None`**: Identity encoding (no error correction)

**Extensibility**: Implement new codes by inheriting from `EncodingBase` and providing:
- Logical-to-physical qubit mapping
- Operation encoding (gates, measurements)
- Syndrome extraction circuits
- Decoder graph construction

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
- **`Composition`**: Ordered compositions whose positive constants set relative child WRST infidelities
- **`PauliTwirling`**: Pauli-twirled channel approximations

#### Localization (`src/Simulation/Noise/Localization/`)
- **`LocalizationBase`**: Abstract noise localization interface
- **`CircuitLevel`**: Realistic circuit-level noise
- **`CodeCapacity`**: Ideal code capacity noise
- **`GateLevel`**: Gate-localized noise models
- **`LocalizationFile`**: File-backed localization data
- **`Phenomenological`**: Phenomenological noise models

**Extensibility**: Add new noise models by:
1. Inheriting from `ChannelBase` for new quantum channels
2. Inheriting from `LocalizationBase` for new noise localization strategies

### 4. Decoding System (`src/Simulation/Decoding/`)

The decoding system implements error correction algorithms:

- **`DecoderBase`**: Abstract decoder interface
- **`MWPM`**: Minimum Weight Perfect Matching backed by PyMatching/libstim

**Extensibility**: Implement new decoders by inheriting from `DecoderBase` and providing:
- Decoder graph construction
- Syndrome decoding logic
- Error correction output

### 5. Simulator System (`src/Simulation/Simulator/`)

The simulator system provides interchangeable quantum state representations:

- **`SimulatorBase`**: Shared simulator interface
- **`StateVector`**: Dense state-vector simulation
- **`DensityMatrix`**: Density-matrix simulation
- **`StabilizerState`**: Efficient stabilizer state simulation
- **`PauliFrame`**: Pauli-frame tracking for Clifford-style workflows
- Supports all Clifford operations and measurements
- Optimized for large-scale simulations

## 🚀 Getting Started

### Prerequisites

- **C++23** compatible compiler (GCC 14+, Clang 16+, MSVC 2022)
- **CMake** 4.1 or higher
- **Python 3** development components and **Qiskit**; Qiskit is the only Python package dependency
- **Eigen3** (linear algebra)
- **TBB** (parallel runtime)
- **pkg-config** (native package discovery)
- **GLPK** (linear programming)
- **COIN-OR CLP** and **CoinUtils** (linear optimization)
- **NLopt** (nonlinear optimization)
- **argparse**, **inipp**, and **nlohmann_json** (configuration and structured data)
- **ALGLIB**, **SCS**, **SCIP**, **QuEST**, **PyMatching/libstim**, and **pybind11**
- **GoogleTest** for the test suite
- **GNUplot** for visualization output

Optional documentation tools:

- **Doxygen** for generated API documentation
- **Graphviz** (`dot`) for Doxygen diagrams
- **LaTeX** (`pdflatex`) and **makeindex** for PDF documentation

### Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/FaultSim.git
cd FaultSim

# Install the Python dependency (Qiskit)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Build the project
cmake -S . -B build
cmake --build build -j

# Generate documentation (optional)
cmake --build build --target docs
```

### Testing

CTest supplies the configured virtual environment's site-packages through `PYTHONPATH`:

```bash
cmake --build build --target tests -j
ctest --test-dir build --output-on-failure
```

When running the test binary directly, activate the virtual environment and set `PYTHONPATH` explicitly:

```bash
source .venv/bin/activate
export PYTHONPATH="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')${PYTHONPATH:+:$PYTHONPATH}"
./build/FaultSimTests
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
CircuitLayouts = Memory(+Z)
LogicalMetric = Infidelity
PhysicalMetric = ChannelInfidelity(WRST)
Encodings = RotatedSurfaceCode(3), RotatedSurfaceCode(5)
Noises = Depolarizing
NoisePlacement = After
Decoders = MWPM

[CodeSim]
DecompositionApproximationTolerance = 0
BatchSize = 1000
ConvergenceThreshold = 0.1
MinPhysicalMetric = 1e-9
MaxPhysicalMetric = 1e-1
Resolution = 73

[DataProcessing]
ConfidenceLevel = 99
MinLogicalView = 0.0
MaxLogicalView = 1.0
DisplayShadedUncertainty = false
DisplayLinearReference = false
SweepFactors = ChannelInfidelity, FaultCount
Simulate = True
Collate = True
Visualize = True

[General]
ClearCache = False
ClearData =
```

Ordered channel composition uses alternating relative-WRST ratios and complete
child identifiers. For example,
`Composition(2|AmplitudeDamping|1|Unitary(Z))` applies `Unitary(Z)` first and
then `AmplitudeDamping`, with child WRST infidelities in a fixed `2:1` ratio.
The ratios do not multiply channel matrices; FaultSim calibrates their common
scale so the completed composition reaches the configured physical metric.

`NoisePlacement` accepts `Before` or `After` and defaults to `After` when omitted.
It controls noise around ordinary operations; reset noise is always applied after
the ideal reset, and measurement noise is always applied before the ideal measurement.
`DecompositionApproximationTolerance` defaults to `0`. A positive value in `[0,1]`
allows a certified relative PTM deviation for stabilizer-channel quasi-distributions;
the reconstructed channel must remain CPTP and preserve the requested WRST infidelity.
State-vector and density-matrix evolution continues to use the exact Kraus channel.
Use `SweepFactors = QuasiDistribution` to visualize the signed decomposition;
`ExactDistribution` is no longer a supported selector.
Conceptual circuit diagrams render uniform single-channel noise as @f$\mathcal{N}@f$,
add channel indices when multiple channel types are localized, and add an @f$r@f$
superscript when relative location strengths differ.

`SweepFactors = FaultCount` generates dual-axis plots per channel infidelity where the selected logical metric
vs fault count (exact points + fit curve) is overlaid with fault-count probability `P(k)` bars.

`ClearCache = True` clears only regenerable derived caches. `ClearData` accepts exact-case module,
submodule, or full identifier targets such as `Data`, `Random`, `CliNR`, or `Nonunitary(2|0)`;
it is intended for explicitly clearing persisted data/resource artifacts that define a run.

## 🔌 Extensibility Guide

### Adding a New Quantum Code

1. **Create the header file** (`src/Simulation/Encoding/MyCode.hpp`):
```cpp
#include "EncodingBase.hpp"

class MyCode : public EncodingBase {
public:
    MyCode(const std::string& encodingArgs,
           const std::string& simulatorIdentifier = "StabilizerState");
    
    void Setup(Noise& noise) override;
    void EncodeCircuit(Noise& noise) override;
    Simulator EncodeState(const PauliEigenstate& initializationState,
                          Noise& noise,
                          const std::string& simulatorIdentifier) override;
    // ... implement other required methods
};
```

2. **Register in Encoding.hpp**:
```cpp
else if (encodingType == "MyCode") {
    encodingBase = std::make_unique<MyCode>(encodingArgs, simulatorIdentifier);
}
```
Also add `MyCode` to `ENCODING_SUBMODULES` so `--clear-data MyCode` can target its persisted artifacts.

### Adding a New Noise Channel

1. **Create the header file** (`src/Simulation/Noise/Channel/MyChannel.hpp`):
```cpp
#include "ChannelBase.hpp"

class MyChannel : public ChannelBase {
public:
    MyChannel(const std::tuple<double, double, std::size_t>& noiseRange,
              const std::string& channelArgs);
    
protected:
    std::vector<Eigen::MatrixXcd> GenerateKrausOperators(
        double channelStrength,
        std::size_t numQubits) const override;

    std::unique_ptr<ChannelBase> Clone() const override;
};
```

2. **Register in Channel.hpp**:
```cpp
else if (channelType == "MyChannel") {
    channelBase = std::make_unique<MyChannel>(noiseRange, channelArgs);
}
```
Also add `MyChannel` to `CHANNEL_SUBMODULES` so `--clear-data MyChannel` can target channel-owned resources.

### Adding a New Decoder

1. **Create the header file** (`src/Simulation/Decoding/MyDecoder.hpp`):
```cpp
#include "DecoderBase.hpp"

class MyDecoder : public DecoderBase {
public:
    MyDecoder(const std::vector<FaultEvent>& faultEvents,
              const Noise& noise);
    
    std::unordered_map<QubitCoordinates, std::vector<char>> Decode(
        const std::vector<Detector>& defects) override;
    std::unique_ptr<DecoderBase> Clone() const override;
};
```

2. **Register in Decoding.hpp**:
```cpp
else if (decoderName == "MyDecoder") {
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
- **Raw simulation data** in binary format
- **Statistical analysis** with confidence intervals
- **Automated visualization** using GNUplot
- **Convergence analysis** and error estimation
- **Performance metrics** and timing information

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

---

**FaultSim** - Advancing quantum error correction research through modular, extensible simulation.
