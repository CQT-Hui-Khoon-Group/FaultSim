# QuEST encoding and noise test coverage

## Scope

`tests/unit/test_encoding_quest_noise.cpp` checks direct (`None`) encoding with
localized noise on the StateVector and DensityMatrix backends. It uses random
brickwork Clifford bodies, explicit +Z inputs, ideal preparation/readout, and
the native decoder result. StabilizerState is outside this file's scope.

## Parameterized workloads

`QuestEncodingNoiseMatrix/QuestEncodingNoiseIntegrationTest` registers five cases:

| Backend | Noise channels | Logical qubits | Brickwork depth | Trials per case |
|---|---|---:|---:|---:|
| StateVector | `Unitary(Z)`, `Unitary(X)` | 11 | 4 | 3 |
| DensityMatrix | `Unitary(Z)`, `Depolarizing(X:1\|Y:1\|Z:1)`, `AmplitudeDamping` | 8 | 4 | 3 |

All cases use `GateLevel` localization and a single-point noise range of `5e-3`.
The shared initializer sets the localization parameter to `5e-3` with fault count
zero, then constructs the noise map.

Each case checks that initialization and execution complete without throwing,
that the native decoder/circuit result exists, and that its trial expectation is
finite and lies in `[0, 1]`.

## Cross-backend workload

`QuestEncodingNoiseCrossSimulator.NoneBrickworkUnitaryNoiseRunsOnBothQuestBackends`
uses the same five-qubit, depth-four body on both backends with
`Unitary(Z)[GateLevel]`, collecting five trials per backend. The noise objects are
constructed with a single-point range of `1e-4`; the shared initializer still sets
the active localization parameter to `5e-3` before constructing the noise maps.

The assertions check valid expectations independently. They do not compare
backend means or establish statistical agreement. Together with the five
parameterized cases, this file registers six tests. These tests cover execution and
range checks; quantitative validation of noisy logical fidelity remains separate.

## Related coverage

CliNR execution on QuEST backends is covered by `CliNRSimulatorBackendTest` in
`tests/unit/test_encoding_clinr.cpp`. It is outside this test matrix.

## Running the tests

From the repository root:

```bash
cmake --build build --target tests --parallel
./build/FaultSimTests --gtest_filter='QuestEncodingNoise*' --gtest_print_time=1
```

GoogleTest timings include fixture setup and execution. Random circuit generation
and cache state affect those timings; they are not isolated per-trial benchmarks.
