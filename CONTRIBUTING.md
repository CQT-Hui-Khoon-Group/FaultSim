# Contributing to FaultSim

This guide sets the code, documentation and test style for FaultSim and the steps for submitting a change.
Installation and build steps are in [README.md](README.md).

## Formatting

Format the code you change with `clang-format` (Clang's code formatter, configured by the repository's
`.clang-format`). It sets 2-space indentation, the 120-column limit, `const std::string& name` alignment, one
parameter per line when a signature wraps, and include order. Use line feed (LF) line endings. Do not reformat code
you are not changing. clang-format adds neither braces nor parentheses, so apply these two rules by hand.

Brace every `if`, `else`, `for`, `while` and `do` body, even a single statement:

```cpp
if (trials == 0) {
  return {};
}
```

Parenthesize a comparison, logical expression or ternary that forms a whole initializer or assigned value, and a
comparison used as a ternary condition:

```cpp
const bool resolved = (acceptedTrials > 0);
weightSum += (accepted ? weight : 0.0);
const std::size_t rounds = ((fields.size() == 3) ? ParsePositiveSize(fields[2], "rounds") : distance);
return (axis == 'Z') ? 'X' : 'Z';
```

## Files

- Write C++23.
- A component folder holds `<Component>Base.hpp` (the interface), one `.hpp`/`.cpp` pair per implementation, and
  `<Component>.hpp` (the factory that builds an implementation from its identifier): `Encoding/EncodingBase.hpp`,
  `Encoding/SteaneCode.hpp`, `Encoding/Encoding.hpp`.
- Declare and document functions in the component header and put non-template bodies in the matching `.cpp`.
  Template bodies stay in the header or in a `.tpp` file included at the end of it.
- Put code in the component that owns the behavior; do not add a file for a single helper.
- No namespaces, including anonymous ones. File-local helpers in a `.cpp` file are `static`.
- Include guards are `#ifndef`/`#define` of the file name in upper snake case with its extension, closed with a
  comment: `CircuitTrace.hpp` uses `CIRCUIT_TRACE_HPP` and ends with `#endif  // CIRCUIT_TRACE_HPP`.
- After the banner and guard come the includes, then forward declarations, aliases and types in dependency order,
  then functions grouped by topic.

Includes form four blocks separated by blank lines:

1. in a `.cpp` file, its own header, quoted;
2. project headers as `<Simulation/...>`;
3. all other angle-bracket headers: libraries, the standard library, `<gtest/gtest.h>`, test helpers;
4. other quoted headers, relative to the including file.

```cpp
#include "RepetitionCode.hpp"

#include <Simulation/Decoding/Decoding.hpp>
#include <Simulation/Noise/Noise.hpp>

#include <algorithm>
#include <stdexcept>
```

### Adding a module

- Add a circuit, encoding, channel, localization or decoder to its factory dispatch and to the submodule list in the
  factory header (`CIRCUIT_SUBMODULES`, `ENCODING_SUBMODULES`, `CHANNEL_SUBMODULES`, `LOCALIZATION_SUBMODULES`,
  `DECODING_SUBMODULES`).
- Clear a cache that can be rebuilt when `ShouldInvalidateCache()` is true (`--clear-cache`). Clear files that define a
  run, such as stored trials, only when `ShouldInvalidateDataCache(module, identifier)` is true
  (`--clear-data`). Delete through `ClearCachePath`, which removes a path at most once per process.

## Naming

| Item | Style | Example |
| --- | --- | --- |
| Classes, structs, functions, named lambdas | PascalCase | `RotatedSurfaceCode`, `GetNoiseParameters()`, `IsSpace` |
| Variables, parameters, members, function-scope constants | camelCase, no prefix or suffix | `batchSize` |
| Global and file-scope constants, macros, enum values | UPPER_SNAKE_CASE, no `k` prefix | `DOUBLE_CACHE_QUANTUM`, `Logging::VERBOSE` |
| Source files | PascalCase, after the main class or topic | `RotatedSurfaceCode.hpp`, `Utility.hpp` |
| Test files | `test_` and snake_case | `tests/unit/test_fault_count_data.cpp` |
| Test suites and test names | PascalCase, no underscores | `TEST(BatchPlanner, RejectsZeroBatches)` |

## Types and constants

- `std::size_t` for counts, sizes, indexes and loop counters; `int` only for signed values (signs, measurement
  outcomes, sentinels, external signed application programming interfaces (APIs)).
- `QubitCoordinates` stores `std::uint16_t`. Narrow with `CheckedIntegerCast` (`Utility/Numeric.hpp`), also before
  passing a value to an external API that takes `int` or a fixed-width type.
- Binary files store counts as `std::uint64_t`.
- Parse numbers from text with `ParseSize`, `ParsePositiveSize`, `ParseUInt64` or `ParseFloatingPoint`
  (`Utility/Strings.hpp`), not `std::stod` or `std::stoul`.
- Pass text as `const std::string&`. Use `std::string_view` only to avoid copying slices of large text, as in Portable
  Document Format (PDF) batching, and document how long the viewed text must live.
- Use `enum class`.
- Give every tolerance, limit, size or tuning value a documented named constant: in the header (`inline constexpr`,
  or `inline const` for a type that cannot be `constexpr`), or at the top of the `.cpp` file when only that file uses
  it. Structural values (0, 1, 2, a sign) and test inputs need no name.

```cpp
////////////////////////////////////////////////////////////
/// @brief Multiplicative interval tolerance used when refining rejection-range boundaries.
////////////////////////////////////////////////////////////
inline constexpr double REJECTION_RANGE_BOUNDARY_LOG_TOLERANCE = 1e-6;
```

## Documentation

Doxygen (the documentation generator behind the `docs` target) reads the `///` blocks.

- Document every declaration in a header (functions, classes, structs, members, enum values, aliases, constants,
  destructors), every file-local helper and every test with a block framed by two lines of 60 slashes, directly above
  it and indented with it. Leave one blank line before the next block. Do not use `///<` or unframed `///` lines.
- Start the block with `@brief`, or with `@file`, `@class Name`, `@struct Name` or `@enum Name` followed by `@brief`.
  Write in the third person: `@brief Builds the decoder graph.`, not `@brief Build the decoder graph.`
  Add a paragraph after a blank `///` line when units, ownership, lifetime, ordering, side effects, cache validity or
  numerical assumptions need it.
- After another blank `///` line, with no blank lines between them, give `@tparam` and `@param` for every named
  parameter, `@return` for every function that returns a value, and `@throws std::type If condition.` for each
  exception the function throws itself.
- An override whose contract is the base contract may use `@copydoc Base::Function`.
- Do not repeat a header block at the `.cpp` definition. A `using Base::Function;` that exposes inherited overloads
  takes a plain `//` comment, because Doxygen would attach a block to one overload only.
- Write `//` comments only for what the code cannot show: a non-obvious reason, an invariant or a numerical
  assumption. Do not narrate.
- Describe the code as it is: no history or comparison with removed code ("now", "no longer", "previously", "new",
  "legacy"), no internal study labels, and every abbreviation spelled out at first use. State behavior first and
  limits explicitly, without promotional or rhetorical wording. Do not change behavior to make a comment true.

Every file starts with a banner: `@file`, `@brief`, an overview of what the file holds and where its job ends, and
the author and tab-size lines. A header:

```cpp
////////////////////////////////////////////////////////////
/// @file BatchPlanner.hpp
/// @brief Splits a trial budget into batches.
///
/// Declares the planner experiments use to size their batches. Running the trials stays with the caller.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#ifndef BATCH_PLANNER_HPP
#define BATCH_PLANNER_HPP

#include <cstddef>
#include <vector>

////////////////////////////////////////////////////////////
/// @brief Largest number of trials in one batch.
////////////////////////////////////////////////////////////
inline constexpr std::size_t MAX_BATCH_SIZE = 100000;

////////////////////////////////////////////////////////////
/// @enum BatchOrder
/// @brief Order of the batch sizes returned by BatchPlanner::Plan.
////////////////////////////////////////////////////////////
enum class BatchOrder {
  ////////////////////////////////////////////////////////////
  /// @brief Largest batch first.
  ////////////////////////////////////////////////////////////
  LARGEST_FIRST,

  ////////////////////////////////////////////////////////////
  /// @brief Smallest batch first.
  ////////////////////////////////////////////////////////////
  SMALLEST_FIRST
};

////////////////////////////////////////////////////////////
/// @class BatchPlanner
/// @brief Splits a trial budget into batches of at most MAX_BATCH_SIZE trials.
////////////////////////////////////////////////////////////
class BatchPlanner {
  public:
    ////////////////////////////////////////////////////////////
    /// @brief Constructs a planner.
    ///
    /// @param batchOrder Order of the sizes returned by Plan().
    ////////////////////////////////////////////////////////////
    explicit BatchPlanner(BatchOrder batchOrder);

    ////////////////////////////////////////////////////////////
    /// @brief Destroys the planner.
    ////////////////////////////////////////////////////////////
    ~BatchPlanner() = default;

    ////////////////////////////////////////////////////////////
    /// @brief Splits @p trials into @p batchCount batch sizes.
    ///
    /// The sizes sum to @p trials and differ by at most one.
    ///
    /// @param trials Total number of trials.
    /// @param batchCount Number of batches.
    /// @return Batch sizes in the configured order.
    /// @throws std::invalid_argument If @p batchCount is zero or a batch would exceed MAX_BATCH_SIZE.
    ////////////////////////////////////////////////////////////
    std::vector<std::size_t> Plan(std::size_t trials, std::size_t batchCount) const;

  private:
    ////////////////////////////////////////////////////////////
    /// @brief Order of the sizes returned by Plan().
    ////////////////////////////////////////////////////////////
    BatchOrder order;
};

#endif  // BATCH_PLANNER_HPP
```

Its source file:

```cpp
////////////////////////////////////////////////////////////
/// @file BatchPlanner.cpp
/// @brief Batch splitting for BatchPlanner.
///
/// Spreads the remainder over the first batches, then applies the configured order.
///
/// Author: Mark Myers II with the aid of Codex
/// Tabsize: 2 spaces
////////////////////////////////////////////////////////////

#include "BatchPlanner.hpp"

#include <algorithm>
#include <stdexcept>

BatchPlanner::BatchPlanner(BatchOrder batchOrder) : order(batchOrder) {
}

std::vector<std::size_t> BatchPlanner::Plan(std::size_t trials, std::size_t batchCount) const {
  if (batchCount == 0) {
    throw std::invalid_argument("BatchPlanner::Plan: batch count is zero");
  }
  std::vector<std::size_t> sizes(batchCount, trials / batchCount);
  for (std::size_t batch = 0; batch < trials % batchCount; ++batch) {
    ++sizes[batch];
  }
  if (sizes.front() > MAX_BATCH_SIZE) {
    throw std::invalid_argument("BatchPlanner::Plan: a batch exceeds MAX_BATCH_SIZE");
  }
  if (order == BatchOrder::SMALLEST_FIRST) {
    std::reverse(sizes.begin(), sizes.end());
  }
  return sizes;
}
```

## Runtime output and files

- Errors throw a standard exception whose message names the function and the failed condition; `main` prints it at
  every logging level.
- Warnings and notices go to `std::cerr` only inside `if (Verbose())`, and warnings start with `Warning:`. Write from
  parallel code through `std::osyncstream`.
- Write every file FaultSim reads back to a temporary file in the same folder and rename it over the target
  (`WriteFileAtomically` in `Utility/DataIO.hpp`).
- When such a file fails to load or validate, delete it and everything derived from it, rebuild it, and print a
  notice only in verbose mode; do not stop the run. Files a user writes, such as initialization (INI) configurations,
  noise JavaScript Object Notation (JSON) files and circuit files, raise errors instead.

```cpp
ExperimentStats stats;
try {
  stats = ReadExperimentStatsFromFile(statsPath);
} catch (const std::runtime_error&) {
  stats = RebuildExperimentStatsFromTrialFiles(dataPath, rejectedPath, lengths, tracksAcceptance);
  if (Verbose()) {
    std::osyncstream(std::cerr) << "Note: rebuilt unreadable " << statsPath.string() << '\n';
  }
}
WriteExperimentStatsToFile(statsPath, stats);
```

## Parallel code

- Use standard execution policies. Use `std::execution::par_unseq` when the whole callback is safe unsequenced;
  private allocations alone do not rule it out. Otherwise use `par` and say why in a comment (a lock, caught
  exceptions, a shared random generator).
- Catch exceptions inside the callback and rethrow after the loop; an exception escaping the callback terminates the
  process. Keep each output slot owned by one iteration, and keep sample order where results depend on it.
- The `Parallel` setting controls only simulation trials. Do not add worker-count settings or serial switches to other
  stages; serial reference versions belong in tests.
- Size explicit worker pools with `UsableCoreCount()` (`Utility/Process.hpp`), not
  `std::thread::hardware_concurrency()`.
- Run external programs with `RunShellCommand`, not `std::system`, which can serialize concurrent calls on macOS. Wait
  for each child and check its status.

## Tests

- Tests use GoogleTest (Google's C++ test framework). Unit tests go in `tests/unit/`, tests across components in
  `tests/integration/`, and benchmarks in `tests/performance/`; the folder decides the label of the suite's CTest
  (CMake's test runner) entry.
- Each suite runs as its own CTest entry in its own working folder, `build/Testing/Suites/<suite>/`, possibly at the
  same time as other suites, so a suite must not depend on files another suite writes. A suite whose tests are each
  long can get one entry per test by adding it to `FAULTSIM_PER_TEST_SUITES` in `CMakeLists.txt`.
- Test files carry the file banner. Every test has a framed `@brief` stating the behavior it checks; fixtures and
  helpers are documented like other code.
- Tests write only under `Testing/` in their working folder. Put a test's own files in a subfolder of
  `GetTestScratchPath()` and read the copied inputs (`tests/unit/data`, `Configs`) from `GetTestFixturesPath()`, the
  build's `build/Testing/Fixtures/`. FaultSim's output goes to the redirected paths (`GetTestResultsPath()`,
  `GetTestDataPath()`).
- Before each test, `test_main.cpp` points `RESOURCES_PATH`, `RESULTS_PATH`, `DATA_PATH`, `LOGGING_PATH` and
  `NOISE_CONFIG_DIR` back at their `Testing/` folders, sets `LOGGING` to `Logging::INFO`, sets `RESET_CACHE` to
  false and empties `CLEAR_DATA_TARGETS`. It does not empty those folders.
- Check results, not only that a cache or fast path was taken: compare with an independent reference, and cover reuse,
  invalidation and rebuilding after a damaged file.

```cpp
////////////////////////////////////////////////////////////
/// @brief A zero batch count is rejected.
////////////////////////////////////////////////////////////
TEST(BatchPlanner, RejectsZeroBatches) {
  const BatchPlanner planner(BatchOrder::SMALLEST_FIRST);
  EXPECT_THROW(planner.Plan(10, 0), std::invalid_argument);
}
```

Build and run the tests as described under Testing in README.md. While developing, run the suites a change can
affect; run the full suite before a pull request:

```bash
cmake --build build --target tests
(cd build && ./FaultSimTests --gtest_filter='BatchPlanner*:Collation*')
ctest --test-dir build -j 6 --output-on-failure
```

When headers or Markdown files change, build the documentation (`scripts/install-deps.sh --docs` installs its tools;
rerun `cmake` afterwards) and check that `build/doxygen-warnings.txt` is empty:

```bash
cmake --build build --target docs
```

The target reads `src`, `README.md` and `CONTRIBUTING.md` with `EXTRACT_ALL = YES`, which hides missing-documentation
warnings. For a full check, run Doxygen on a copy of `build/Doxyfile` with `EXTRACT_ALL = NO` and `tests` added to
`INPUT`.

## Commits and pull requests

- Work on a branch, keep each commit and pull request to one change, and rebase before opening the pull request:

  ```bash
  git remote add upstream <web address of the main FaultSim repository>
  git checkout -b fix/worker-pool-size
  git fetch upstream
  git rebase upstream/main
  ```

- Commit messages are `type(scope): subject`, followed by one short paragraph or a few `- ` bullets:

  ```text
  fix(parallel): size worker pools from the cores the process may use

  - add UsableCoreCount, which follows a job's core set and processor quota
  - use it for trial, localization and renderer workers
  ```

- A maintainer reviews and approves every pull request. Describe it with this template:

  ```markdown
  ## Summary
  What changed and why.

  ## Tests
  - [ ] Suites the change affects pass
  - [ ] `ctest --test-dir build -j 6 --output-on-failure` passes
  - [ ] `docs` builds with an empty `build/doxygen-warnings.txt` (when headers or Markdown changed)

  ## Checklist
  - [ ] Follows this guide
  - [ ] No compiler warnings
  - [ ] README.md and `Configs/` updated where they describe changed behavior

  Closes #(issue number)
  ```

Questions: Mark Myers II, [markbmyersii@nus.edu.sg](mailto:markbmyersii@nus.edu.sg).
