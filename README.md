# FaultSim: A Modular Quantum Simulation Framework

[![C++ Standard](https://img.shields.io/badge/C%2B%2B-23-blue)](https://isocpp.org/std/the-standard)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

FaultSim is a comprehensive, modular quantum error correction (QEC) simulation framework designed for research in fault-tolerant quantum computing. It provides a flexible architecture for simulating various quantum error correction codes, noise models, and decoding algorithms with high performance and extensibility.

## 🎯 Overview

FaultSim enables researchers to:
- **Simulate diverse QEC codes** including surface codes, stabilizer codes, and custom encodings
- **Model realistic noise** with customizable quantum channels and localization strategies
- **Compare decoding algorithms** including MWPM, UF, and custom decoders
- **Analyze fault tolerance** through comprehensive statistical analysis and visualization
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
│       │   ├── BellPair.hpp      # Bell pair generation
│       │   └── Random.hpp        # Random Clifford circuits
│       ├── Encoding/             # Quantum error correction codes
│       │   ├── EncodingBase.hpp  # Abstract encoding interface
│       │   ├── RotatedSurfaceCode.hpp
│       │   ├── SteaneCode.hpp    # Steane code implementation
│       │   └── None.hpp          # No encoding (logical=physical)
│       ├── Noise/                # Noise modeling system
│       │   ├── Channel/          # Quantum channels
│       │   │   ├── ChannelBase.hpp
│       │   │   ├── Depolarizing.hpp
│       │   │   ├── AmplitudeDamping.hpp
│       │   │   └── Unitary.hpp
│       │   └── Localization/     # Noise localization strategies
│       │       ├── LocalizationBase.hpp
│       │       ├── CircuitLevel.hpp
│       │       ├── CodeCapacity.hpp
│       │       └── Phenomenological.hpp
│       ├── Decoding/             # Error correction decoders
│       │   ├── DecoderBase.hpp   # Abstract decoder interface
│       │   └── MWPM.hpp          # Minimum Weight Perfect Matching
│       ├── Formalism/            # Quantum state representation
│       │   └── StabilizerState.hpp
│       ├── Experiment/           # Experiment orchestration
│       ├── Collation/            # Data aggregation and analysis
│       ├── Visualization/        # Plotting and visualization
│       ├── Configurator/         # Configuration management
│       ├── Logging/              # Logging and progress tracking
│       ├── Progress/             # Progress reporting
│       ├── Numerics/             # Statistical and numerical utilities
│       ├── Graph/                # Graph data structures
│       └── Utility/              # Common utilities and types
├── include/                      # Third-party headers
├── Configs/                      # Configuration files
├── Resources/                    # Circuit and noise model resources
├── Data/                         # Simulation output data
├── Results/                      # Analysis and visualization results
└── docs/                         # Generated documentation
```

## 🔧 Core Components

### 1. Circuit System (`src/Simulation/Circuit/`)

The circuit system provides a flexible framework for defining quantum circuits:

- **`CircuitBase`**: Abstract interface for all circuit types
- **`Memory`**: State preparation and memory experiments
- **`BellPair`**: Bell pair generation and entanglement experiments
- **`Random`**: Random Clifford circuit generation

**Extensibility**: Add new circuit types by inheriting from `CircuitBase` and implementing the required interface.

### 2. Encoding System (`src/Simulation/Encoding/`)

The encoding system implements quantum error correction codes:

- **`EncodingBase`**: Abstract interface for all encoding schemes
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
- **`Unitary`**: Unitary error channels

#### Localization (`src/Simulation/Noise/Localization/`)
- **`LocalizationBase`**: Abstract noise localization interface
- **`CircuitLevel`**: Realistic circuit-level noise
- **`CodeCapacity`**: Ideal code capacity noise
- **`Phenomenological`**: Phenomenological noise models

**Extensibility**: Add new noise models by:
1. Inheriting from `ChannelBase` for new quantum channels
2. Inheriting from `LocalizationBase` for new noise localization strategies

### 4. Decoding System (`src/Simulation/Decoding/`)

The decoding system implements error correction algorithms:

- **`DecoderBase`**: Abstract decoder interface
- **`MWPM`**: Minimum Weight Perfect Matching using PyMatching

**Extensibility**: Implement new decoders by inheriting from `DecoderBase` and providing:
- Decoder graph construction
- Syndrome decoding logic
- Error correction output

### 5. Formalism (`src/Simulation/Formalism/`)

The formalism system provides quantum state representation:

- **`StabilizerState`**: Efficient stabilizer state simulation
- Supports all Clifford operations and measurements
- Optimized for large-scale simulations

## 🚀 Getting Started

### Prerequisites

- **C++23** compatible compiler (GCC 14+, Clang 16+, MSVC 2022)
- **CMake** 3.16 or higher
- **Python 3.8+** with PyMatching
- **Eigen3** (linear algebra)
- **GLPK** (linear programming)
- **COIN-OR** (optimization)
- **NLopt** (nonlinear optimization)
- **Doxygen** (documentation generation)

### Installation

```bash
# Clone the repository
git clone https://github.com/your-repo/FaultSim.git
cd FaultSim

# Install Python dependencies
pip install pymatching

# Build the project
mkdir build && cd build
cmake ..
make -j$(nproc)

# Generate documentation (optional)
make docs
```

### Basic Usage

```bash
# Run with default configuration
./FaultSim

# Run with custom configuration
./FaultSim --config Configs/MyConfig.ini

# Run specific simulation stages
./FaultSim --simulate --collate --visualize
```

### Configuration

FaultSim uses INI-style configuration files. Key sections:

```ini
[CodeInit]
CircuitLayouts = Memory(Z)
LogicalMetric = Infidelity
PhysicalMetric = ChannelInfidelity(WRST)
Encodings = RotatedSurfaceCode(3), RotatedSurfaceCode(5)
Noises = Depolarizing
Decoders = MWPM

[CodeSim]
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
```

`SweepFactors = FaultCount` generates dual-axis plots per channel infidelity where the selected logical metric
vs fault count (exact points + fit curve) is overlaid with fault-count probability `P(k)` bars.

## 🔌 Extensibility Guide

### Adding a New Quantum Code

1. **Create the header file** (`src/Simulation/Encoding/MyCode.hpp`):
```cpp
#include "EncodingBase.hpp"

class MyCode : public EncodingBase {
public:
    MyCode(const CircuitLayout& logicalLayout, 
           const std::unordered_map<QubitCoordinates, std::vector<int>>& observedQubits,
           const std::unordered_map<std::string, int>& codeParams,
           const Noise& noise);
    
    void Setup() override;
    void EncodeCircuit(const Noise& noise) override;
    CircuitLayout EncodeLogicalOperation(const std::string& logicalOperation,
                                       const std::vector<QubitCoordinates>& logicalQubits,
                                       const int logicalCycleIndex,
                                       const Noise& noise) override;
    // ... implement other required methods
};
```

2. **Register in Encoding.hpp**:
```cpp
else if (encodingType == "MyCode") {
    auto codeParams = parseMyCodeArgs(encodingArgs);
    encodingBase = std::make_unique<MyCode>(circuitLayout, observedQubits, codeParams, noise);
}
```

### Adding a New Noise Channel

1. **Create the header file** (`src/Simulation/Noise/Channel/MyChannel.hpp`):
```cpp
#include "ChannelBase.hpp"

class MyChannel : public ChannelBase {
public:
    MyChannel(const std::tuple<double, double, int>& noiseRange, 
              const std::string& channelArgs);
    
protected:
    std::vector<Eigen::Matrix2cd> GenerateKrausOperators(double channelStrength) const override;
    std::unique_ptr<ChannelBase> Clone() const override;
};
```

2. **Register in Channel.hpp**:
```cpp
else if (channelType == "MyChannel") {
    channelBase = std::make_unique<MyChannel>(noiseRange, channelArgs);
}
```

### Adding a New Decoder

1. **Create the header file** (`src/Simulation/Decoding/MyDecoder.hpp`):
```cpp
#include "DecoderBase.hpp"

class MyDecoder : public DecoderBase {
public:
    MyDecoder(const Graph<int, double>& decodingGraph);
    
    std::vector<std::pair<int, int>> Decode(const std::vector<int>& defects) override;
    std::unique_ptr<DecoderBase> Clone() const override;
};
```

2. **Register in Decoding.hpp**:
```cpp
else if (decoderName == "MyDecoder") {
    decoders[decoderName] = std::make_unique<MyDecoder>(decodingGraph);
}
```

## 📊 Performance Features

- **Parallel Processing**: Full parallelization using C++17 execution policies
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

FaultSim generates comprehensive outputs:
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
- **PyMatching** for MWPM decoding
- **GNUplot** for visualization
- **COIN-OR** for optimization algorithms

## 📞 Support
For questions, issues, or contributions, please contact:
- **Mark Myers II**: [mbmyersii@u.nus.edu](mailto:mbmyersii@u.nus.edu)

---

**FaultSim** - Advancing quantum error correction research through modular, extensible simulation.
