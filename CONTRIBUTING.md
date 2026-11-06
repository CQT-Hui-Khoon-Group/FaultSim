# Contributing to FaultSim

Thank you for your interest in contributing to FaultSim! This document outlines the coding standards, documentation requirements, and contribution process that align with the project's established patterns and conventions.

## 📋 Table of Contents

- <a href="#code-style-and-standards">Code Style and Standards</a>
- <a href="#documentation-standards">Documentation Standards</a>
- <a href="#naming-conventions">Naming Conventions</a>
- <a href="#file-organization">File Organization</a>
- <a href="#testing-requirements">Testing Requirements</a>
- <a href="#pull-request-process">Pull Request Process</a>
- <a href="#development-workflow">Development Workflow</a>

## 🎨 Code Style and Standards

### General Formatting

- **Indentation**: Use **2 spaces** (not tabs)
- **Line Endings**: Unix-style (LF)

Parenthesize comparison and logical expressions used as assignment values, including
variable initializers and compound assignments. Also parenthesize ternary assignment
values and comparison/logical conditions within ternary expressions. Preserve existing
parentheses and avoid redundant pairs.

### C++ Standards

- **C++ Standard**: C++23
- **Compiler**: GCC 12+ or Clang 18+ with libstdc++ and TBB (Homebrew GCC on macOS)
- **Build System**: CMake 3.28+ with Ninja

### Parallel Execution

Use standard execution policies for parallel loops. Prefer
`std::execution::par_unseq` when the complete callback is safe for unsequenced
execution; otherwise use `std::execution::par` and document the synchronization
or other restriction requiring it. In particular, ALGLIB fits and mutex-protected
fault extraction require `par`. Private allocations alone do not rule out
`par_unseq`. Preserve independent output ownership and required sample order.
Catch callback exceptions and rethrow after the algorithm when errors must reach
the caller; exceptions escaping a standard-policy callback terminate the process.
TBB may remain linked as the standard library's parallel backend.
`Parallel` controls only core simulation trials. Collation and visualization use
parallel policies unconditionally; do not add worker-count settings or serial
switches for those stages. Serial reference implementations belong in tests.
Use `RunShellCommand` for external renderer commands: `std::system` can serialize
concurrent calls on macOS. Wait for each specific child and retain failure checks.

### Code Structure

#### Header Files (.hpp)

```cpp
////////////////////////////////////////////////////////////
/// @file MyComponent.hpp
/// @brief Brief description of the component.
///
/// Detailed description explaining the purpose, functionality,
/// and usage of this component. Include any important design
/// decisions or architectural considerations.
///
/// Author: Your Name
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef MY_COMPONENT_HPP
#define MY_COMPONENT_HPP

#include <Simulation/Relevant/Header.hpp>

#include <unordered_map>
#include <filesystem>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <sstream>
#include <utility>
#include <memory>
#include <string>
#include <vector>
#include <tuple>
#include <regex>
#include <map>

////////////////////////////////////////////////////////////
/// @brief Number of iterations to run of the circuit.
///
/// Optional detailed description. 
////////////////////////////////////////////////////////////
const int NUM_ITERATIONS = 100000;

////////////////////////////////////////////////////////////
/// @class MyComponent
/// @brief Brief description of the class.
///
/// Detailed description of the class, its responsibilities,
/// and how it fits into the overall architecture.
////////////////////////////////////////////////////////////
class MyComponent : public MyBaseComponent {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Brief description of the method.
    ///
    /// Detailed description of what the method does, including
    /// any important implementation details or side effects.
    ///
    /// @param paramName Description of the parameter.
    /// @return Description of the return value.
    /// @throws std::runtime_error Description of when this exception is thrown.
    ////////////////////////////////////////////////////////////
    ReturnType MethodName(
        const ParamType& paramName);

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Brief description of the member variable.
    ////////////////////////////////////////////////////////////
    MemberType memberVariable; 
};

#endif // MY_COMPONENT_HPP
```

#### Source Files (.cpp)

```cpp
////////////////////////////////////////////////////////////
/// @file MyComponent.cpp
/// @brief Implementation of the MyComponent class.
///
/// This file contains the implementation of the MyComponent class,
/// including all method definitions and internal helper functions.
///
/// Author: Your Name
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "MyComponent.hpp"

ReturnType MyComponent::MethodName(
    const ParamType& paramName) {
  // Implementation here
  return returnValue;
}
```

### Braces and Spacing

Brace every `if`, `else`, `for`, `while` and `do` body, including a single statement: the
opening brace ends the statement's line and the closing brace stands on its own line.

```cpp
// Function definitions
void FunctionName(
    const std::string& parameter) {
  // Function body
}

// Class definitions
class MyClass {
  public:
    // Public members
  private:
    // Private members
};

// Control structures
if (condition) {
  // Code block
} else {
  // Alternative code block
}

for (const auto& item : container) {
  // Loop body
}

// Named lambda expressions use PascalCase
auto TransformValue = [](const auto& param) {
  return param * 2;
};
```

### Comments

- Use `///` for documentation (Doxygen)
- Use `//` only for what the code does not show: the reason for a non-obvious choice, an
  invariant, or a numerical assumption. Do not narrate what a statement or loop already says.
- Use direct, specific language. Avoid stock contrast formulas, rhetorical disclaimers,
  promotional adjectives, and sentences that merely announce an explanation. State the
  behavior first and describe any limitation explicitly; preserve safety requirements
  and scientific uncertainty.

### Dynamic Module Registration

- When adding a circuit, encoding, channel, localization, or decoder implementation, update both the factory dispatch and the matching inline submodule array, such as `CIRCUIT_SUBMODULES`, `ENCODING_SUBMODULES`, or `CHANNEL_SUBMODULES`.
- `--clear-cache` should only remove regenerable derived caches.
- `--clear-data` targets exact-case module, submodule, or full identifier strings and is allowed to remove persisted run-defining artifacts only when explicitly requested.
- Use `ClearCachePath(...)` for clear-cache and clear-data deletion so a regenerated path is not removed again later in the same process.

## 📚 Documentation Standards

### File Organization and Declarations

Keep tightly coupled implementation in the same component: circuit page generation
and PDF composition belong in `CircuitVisualization`, frame composition and renderer
scratch in `VisualizationHelpers`, and saved-trial selection/replay in `CircuitTrace`.
Complete plot workflows, including fault-count sweeps, belong in `Visualization`;
their reusable styling and drawing helpers belong in `VisualizationHelpers`.
Do not split a helper into a separate file merely because it has its own function.

Place includes first, followed by forward declarations, independent aliases, and
related type definitions in dependency order. Keep these out of the middle of the
function API or implementation; group related functions together below them.

Use conventional `#ifndef`/`#define` include guards. Derive the
guard from the filename in uppercase with underscores between words, including
the extension: `CircuitTrace.hpp` uses `CIRCUIT_TRACE_HPP`. Do not add
namespaces. Declare and document functions in their component header and implement
non-template bodies in the corresponding implementation file. Template definitions
remain visible in headers or their included `.tpp` files. Keep test cases in their
GoogleTest source files. Use internal linkage for file-local test helpers.

Document functions at their header declarations; do not repeat those documentation
blocks at the corresponding `.cpp` definitions. Keep documentation at the definition
for file-local helpers that have no header declaration.

Keep includes together at the start of the file, after the file banner and header
guard. Do not interleave includes with declarations or definitions. Preserve required
conditional guards and configuration-macro ordering for conditional includes.
Template implementation includes (`.tpp`) belong after the class declarations they
define.
Group consecutive declarations under one shared feature guard.
Document destructors too, including explicitly defaulted destructors. Use a short
description unless resource cleanup or lifetime behavior needs explanation.

Prefer `const std::string&` for ordinary text. Retain `std::string_view` only where
source slices avoid material allocation/copy costs: PDF batching references slices
of retained TeX source. Frame streaming passes reusable owned strings by const
reference, without allocating a string for each write. Document the lifetime/consumption contract at those APIs.

Keep a function signature on one line when it fits. Keep its return type and function
name together; if parameters need to wrap, put each parameter on its own line. Preserve explicit
comparison/conditional parentheses. Prefer descriptive identifiers over comments
that narrate statements; retain concise explanations of non-obvious invariants,
numerical assumptions, ownership, or rendering-equivalence requirements.

File banners identify `Mark Myers II with the aid of Codex` and `Tabsize: 2 spaces`.
Every file banner also has a short overview after its `@brief`, separated by a blank
`///` line. Explain what the file contains and where its responsibilities end,
adding context beyond the brief. Separate the overview from the author lines in the same way.

### Documentation Block Format

Throughout `src` and `tests`, place documentation in standalone `///` blocks
immediately before the documented declaration, definition, or test. Enclose every
block with matching slash-only separator lines, including single-line descriptions.

Leave one blank line between a declaration or definition and the next documentation
block, including adjacent member variables, constants, aliases, and functions.

Within function documentation, separate the brief/description from the first
`@param` or `@tparam` entry with a blank `///` line. Keep the parameter entries
together without blank lines between them.

Separate a brief from any explanatory paragraph with a blank `///` line too.
For types, members and functions, add that paragraph when ownership, lifetime,
units, ordering, side effects, cache validity or numerical assumptions need context.
Keep self-explanatory fields brief; extra prose is not required for every declaration.
Put explanatory paragraphs before the parameter/return entries so the contract reads
in order: summary, context, then individual inputs and outputs.

Document every named function parameter with `@param`, including private helpers,
overloads, callbacks, and parameters with default values. Describe its role and any
relevant units, ownership, and output behavior.

```cpp
////////////////////////////////////////////////////////////
/// @brief Description of the documented item.
////////////////////////////////////////////////////////////
```

Apply this format to file headers, classes, structs, functions, tests, helpers,
members, enum values, type aliases, and globals/constants. Indent the entire block
to match its declaration. Give each member its own preceding block; do not use
trailing `///<` comments or unframed `/// @brief` lines. Ordinary implementation
comments explaining local logic may continue to use `//` without separators.

Use an ordinary comment for a `using` declaration that exposes inherited overloads;
their contracts belong to the base declarations. Do not attach one overload's
parameter documentation to the entire overload set.

### Required Documentation Tags

Every public interface must include:

#### For Files
```cpp
////////////////////////////////////////////////////////////
/// @file MyComponent.cpp
/// @brief Implementation of the MyComponent class.
///
/// This file contains the implementation of the MyComponent class,
/// including all method definitions and internal helper functions.
///
/// Author: Your Name
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////
```

#### For Classes and Structs
```cpp
////////////////////////////////////////////////////////////
/// @class ClassName
/// @brief Brief description of the class.
///
/// Detailed description of the class, its responsibilities,
/// and how it fits into the overall architecture.
////////////////////////////////////////////////////////////
```

Use `@struct` for a struct. Describe what a record represents and document each field,
including units, index ordering, and storage constraints where relevant. Type aliases
must explain the meaning and order of their elements; constants must explain what
their values represent. Keep these contracts aligned with the implementation rather
than implying validation, fallbacks, or library equivalence that the code does not provide.

### For Class and Struct Members

```cpp
  private:
    ////////////////////////////////////////////////////////////
    /// @brief description of member variable aMember
    ////////////////////////////////////////////////////////////
    int aMember;
```

#### For Functions/Methods
```cpp
////////////////////////////////////////////////////////////
/// @brief Brief description of what the function does.
///
/// Detailed description of the function's behavior, including
/// any important implementation details, side effects, or
/// performance characteristics.
///
/// @param paramName Description of the parameter, including type and purpose.
/// @return Description of the return value and its meaning.
/// @throws std::exception_type Description of when and why this exception is thrown. [only include manually thrown exceptions]
/// @note Important notes about usage, limitations, or implementation details. [Not required]
////////////////////////////////////////////////////////////
```

#### For Enums
```cpp
////////////////////////////////////////////////////////////
/// @enum EnumName
/// @brief Brief description of the enumeration.
///
/// Detailed description of the enumeration's purpose and usage.
////////////////////////////////////////////////////////////
```

### Documentation Examples

#### Good Documentation

The following illustrates a hypothetical API contract; document actual functions
according to their implementation, including their fidelity convention.

```cpp
////////////////////////////////////////////////////////////
/// @brief Computes the fidelity between two quantum states.
///
/// Uses the squared Uhlmann fidelity convention:
/// \f$F(\rho,\sigma) = (\operatorname{Tr}\sqrt{\sqrt{\rho}\sigma\sqrt{\rho}})^2\f$.
/// Both inputs must be normalized density matrices.
///
/// @param rho First density matrix (must be Hermitian and positive semidefinite).
/// @param sigma Second density matrix (must be Hermitian and positive semidefinite).
/// @return Fidelity value in the range [0,1], where 1 indicates identical states.
/// @throws std::invalid_argument if matrices have different dimensions.
/// @throws std::runtime_error if matrix operations fail (e.g., non-positive eigenvalues).
////////////////////////////////////////////////////////////
double ComputeFidelity(
    const Eigen::MatrixXcd& rho, 
    const Eigen::MatrixXcd& sigma);
```

#### Poor Documentation
```cpp
/// Computes fidelity
double ComputeFidelity(const Eigen::MatrixXcd& rho, const Eigen::MatrixXcd& sigma);
```

## 🏷️ Naming Conventions

### Classes and Structs
- **PascalCase**: `RotatedSurfaceCode`, `SteaneCode`, `AmplitudeDamping`
- **Descriptive**: Names should clearly indicate the purpose
- **Consistent**: Use established patterns in the codebase

### Functions and Methods
- **PascalCase**: `Setup()`, `EncodeCircuit()`, `GetNoiseParameters()`
- **Verbs**: Start with action words (Get, Set, Compute, Initialize, Check, etc.)
- **Clear purpose**: Function names should indicate what they do

### Variables
- **camelCase**: `circuitLayout`, `noiseParameter`, `batchSize`
- **Descriptive**: Avoid abbreviations unless very common
- **Counts and indexes**: Use `std::size_t` for in-memory counts, container indexes, and loop counters that cannot be negative.
- **Compact coordinates**: Keep `std::uint16_t` for `QubitCoordinates` storage and use checked conversion when narrowing from a wider runtime value.
- **Binary schemas**: Prefer explicit fixed-width fields such as `std::uint64_t` for stable owned binary count fields; ordinary transient container sizes that are read back as `std::size_t` may remain `std::size_t`.
- **External APIs**: Use the API-required type at the boundary, and use `CheckedIntegerCast` before narrowing to `int` or fixed-width integer types.
- **Parsing**: Use shared string parsers such as `ParseSize`, `ParsePositiveSize`, `ParseUInt64`, and `ParseFloatingPoint`; avoid local standard-library string-to-number parsing.
- **Signed domains**: Keep `int` for real signed values such as sentinels, measurement signs/outcomes, enum display, signed plotting ranges, and external signed APIs.
- **Constants**:
  - **`UPPER_SNAKE_CASE`** for global constants, file-scope constants, and macros (e.g. `MAX_ITERATIONS`, `DEFAULT_CONFIG_FILE`, `DOUBLE_CACHE_QUANTUM`)
  - **`camelCase`** for function-scope immutable values and ordinary local variables (e.g. `convergenceThreshold`, `sampleCount`)
  - **Do not** use a leading `k` + `PascalCase` prefix (Chromium/Google style such as `kSkippedNoData`); name global constants in `UPPER_SNAKE_CASE` instead (`SKIPPED_NO_DATA`)
  - **Enum enumerators** follow the same `camelCase` rule when they are project-defined (e.g. `CombinedPlotResult::skippedNoData`)

### Files
- **PascalCase**: `RotatedSurfaceCode.hpp`, `MinimumWeightPerfectMatching.cpp`
- **Consistent**: Match the primary class/function name in the file or describe the purpose of the file (e.g. Utility.hpp)

### Examples

```cpp
// Classes
class RotatedSurfaceCode : public EncodingBase { };
class AmplitudeDamping : public ChannelBase { };

// Functions
void Setup();
void EncodeCircuit(
    const Noise& noise);
std::vector<double> GetNoiseParameters() const;

// Variables
std::string circuitIdentifier;
std::size_t batchSize;
double convergenceThreshold;

// Constants (module-level globals)
const std::string DEFAULT_CONFIG_FILE = "Configs/Default.ini";
const std::size_t MAX_ITERATIONS = 1000;

// Constants (constexpr / file-scope immutable)
inline constexpr double DOUBLE_CACHE_QUANTUM = 1e-15;
constexpr std::size_t SHOTS_PER_CASE = 3;

// Files
RotatedSurfaceCode.hpp
AmplitudeDamping.hpp
```

## 📁 File Organization

### Directory Structure
Follow the established pattern:

```
src/Simulation/
├── ComponentType/
│   ├── ComponentBase.hpp      # Abstract base class
│   ├── SpecificComponent.hpp  # Concrete implementation
│   └── AnotherComponent.hpp   # Another implementation
```

### Include Guards
Use the pattern: `COMPONENT_NAME_HPP`

```cpp
#ifndef ROTATED_SURFACE_CODE_HPP
#define ROTATED_SURFACE_CODE_HPP
// ... content ...
#endif // ROTATED_SURFACE_CODE_HPP
```

### Include Order

Use the repository's `.clang-format` configuration as the authority. Its include groups are:

1. The corresponding header for a source file, when applicable
2. Project headers written as `<Simulation/...>`
3. Quoted GoogleTest headers (`"gtest/..."`) in tests
4. Remaining angle-bracket headers, including third-party and standard-library headers
5. Remaining quoted local headers

```cpp
#include <Simulation/Encoding/EncodingBase.hpp>

#include <alglib/interpolation.h>
#include <Eigen/Dense>

#include <unordered_map>
#include <filesystem>
#include <algorithm>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <sstream>
#include <utility>
#include <memory>
#include <string>
#include <vector>
#include <tuple>
#include <regex>
#include <map>
```

Use `clang-format` for code formatting and include ordering.
For documentation-only changes, avoid reformatting unrelated code. The formatter
preserves explicit parentheses and does not insert braces, so add them as described under
Braces and Spacing.

## 🧪 Testing Requirements

Configure the native project, build the excluded test target explicitly, and run both registered CTest entries:

```bash
cmake -S . -B build -G Ninja
cmake --build build --target tests
ctest --test-dir build --output-on-failure
```

The application and tests require no Python, Qiskit, or pybind11. Run the test binary
directly with `(cd build && ./FaultSimTests)` to retain CTest's working directory.

Native Clifford tests compare signed Pauli-generator images against independent
retained-layer interpretations. State comparisons from all-zero input alone are
insufficient. They also check exact small-group coverage and sampling weights,
declared register width for empty or partially touched bodies, and cache reuse.
Keep these tests mandatory across runtime environments. Native seeded
outputs are checked for reproducibility and unitary action. The large-register benchmark reports timing without imposing
a machine-dependent timing threshold.

For collation optimizations, test numerical results as well as reuse behavior.
Confidence-bound selection must preserve fitted-sample alignment across fault counts.
Same-run reuse must still check expected outputs, input metadata, and analysis settings, preserve each
parent's aggregate, and allow regeneration after a failed attempt. Keep completion
tracking local to one invocation; changed analysis settings must invalidate its entries.
Metadata-based input freshness is not a content checksum: tests and documentation
must not claim detection of same-size edits that preserve timestamps.
Circuit-rendering tests should compare cached vector-page assembly with direct
rendering, including page order and dimensions, controls, measurement outcomes,
wire lifetimes, and both themes. Shared page caches are invocation-local; retain
the complete TeX source so each diagram can also be compiled independently.
Saved-record indexes must preserve uniform selection across unequal batch sizes,
replay seeds and fault configurations. Test concurrent cache publication, source
append/rewrite invalidation, corrupt sidecars, and propagation of malformed source data.
Report batch wall time separately from overlapping worker-phase timings.
The numeric-page compositor reuses TikZ symbol artwork and emits straight vector paths.
Keep its accepted syntax narrow: unknown commands, coordinate systems, styles, scopes,
and unsupported anchor routes must fall back to the original page, never be dropped.
Compare optimized PDFs against standalone TeX, including bounds, text, colors and wires.
For the required Cairo/Poppler backend, also compare imported glyphs, common-width
assembly, both backgrounds, and unsupported-page fallbacks. Native composition
must preserve circuit pages as vector artwork.
Shared-symbol tests must cover concurrent requests, reordered local symbol identifiers,
and theme isolation. Fallback-page tests must cover exact reuse, changed content/themes,
concurrent requests and failed-compilation retries. Share immutable atlas bytes; keep mutable drawing objects private.

When public documentation changes, also verify the documentation target:

```bash
cmake --build build --target docs
```

Review the output for warnings as well as checking the exit status. The default
Doxygen configuration uses `EXTRACT_ALL = YES`, which suppresses missing-member
warnings. For a documentation audit, use a temporary configuration with
`EXTRACT_ALL = NO`, `EXTRACT_PRIVATE = YES`, `EXTRACT_STATIC = YES`,
`EXTRACT_ANON_NSPACES = YES`, and `WARN_NO_PARAMDOC = YES` to
check internal helpers too. Include both `src` and `tests` in that audit's `INPUT`;
the normal documentation target does not include the test sources. Local function-scope
records, aliases, and static variables still need source review.
Treat implementation behavior as authoritative: document assumptions, fallback
conditions, return-value ordering, and serialization details without adding runtime
changes merely to make an existing comment true.

## 🔄 Pull Request Process

### Before Submitting

1. **Code Review**: Review your own code for:
   - Adherence to style guidelines
   - Complete documentation
   - Proper error handling
   - Performance considerations

2. **Documentation**: Update relevant documentation
   - README.md if adding new features
   - Code comments for new interfaces
   - Configuration examples if needed

### Pull Request (PR) Template

```markdown
## Description
Brief description of the changes and their purpose.

## Type of Change
- [ ] Bug fix (non-breaking change which fixes an issue)
- [ ] New feature (non-breaking change which adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [ ] Documentation update

## Testing
- [ ] Relevant targeted tests completed
- [ ] Full CTest suite completed

## Documentation
- [ ] Code documentation updated
- [ ] README updated (if applicable)
- [ ] Configuration examples updated (if applicable)

## Checklist
- [ ] Code follows the established style guidelines
- [ ] All public interfaces are documented
- [ ] Error handling is implemented where appropriate
- [ ] Performance considerations have been addressed
- [ ] No compiler warnings
- [ ] No memory leaks (checked with valgrind/sanitizers)

## Related Issues
Closes #(issue number)
```

### Review Process

1. **Manual Review**: At least one maintainer reviews:
   - Code quality and style
   - Documentation completeness
   - Architectural consistency
   - Performance implications

2. **Approval**: PR requires approval from at least one maintainer

## 🚀 Development Workflow

### Setting Up Development Environment

1. **Fork the repository**
2. **Clone your fork**
   ```bash
   git clone https://github.com/your-username/FaultSim.git
   cd FaultSim
   ```

3. **Install the dependencies and build** (see Installation in `README.md`)
   ```bash
   scripts/install-deps.sh
   cmake -S . -B build -G Ninja
   cmake --build build
   ```

4. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

### Development Guidelines

1. **Small, Focused Changes**: Keep commits and PRs focused on a single feature or fix

2. **Regular Commits**: Commit frequently with descriptive messages
   ```bash
   git commit -m "Add RotatedSurfaceCode encoding implementation

   - Implements logical-to-physical qubit mapping
   - Adds syndrome extraction circuits
   - Includes error handling for documented failure modes
   - Updates documentation with usage examples"
   ```

3. **Rebase Before PR**: Keep your branch up to date
   ```bash
   git fetch origin
   git rebase origin/main
   ```

4. **Test Locally**: Always test your changes before submitting

### Code Review Checklist

Before submitting for review, ensure:

- [ ] Code compiles without warnings
- [ ] Documentation is complete and accurate
- [ ] Error handling is appropriate
- [ ] Performance is acceptable
- [ ] Code follows established patterns
- [ ] No hardcoded values or magic numbers
- [ ] No memory leaks or resource leaks

## 🤝 Getting Help

If you have questions about contributing:

1. **Check existing documentation**: README.md, code comments, and this file
2. **Contact maintainers**: Email [mbmyersii@u.nus.edu](mailto:mbmyersii@u.nus.edu)

---

Thank you for contributing to FaultSim! Your contributions help advance quantum computing research and improve the framework.
