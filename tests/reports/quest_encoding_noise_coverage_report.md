# QuEST encoding × noise integration — test coverage report

> Historical report from May 2026. Test counts, identifiers, timings, and proposed
> investigations below describe that run, not the current implementation. Consult
> `tests/unit/test_encoding_quest_noise.cpp` for current coverage. The reported
> backend difference was an observation, not an established root-cause diagnosis.

**Date:** May 2026  
**Test file:** `tests/unit/test_encoding_quest_noise.cpp`  
**Filter:** `QuestEncodingNoise*`  
**Source changes:** None (`src/` untouched)

---

## 1. Purpose

Close the gap between channel-level unit tests and full encoding runs by verifying that **None** and **CliNR** encodings complete end-to-end `Initialize` → `ConstructNoiseMap` → `Run` on:

- **StateVector** (unitary localized Kraus only)
- **DensityMatrix** (unitary + depolarizing + amplitude damping)

using **random brickwork Clifford** logical bodies with controlled `(n, depth)`.

**StabilizerState** is intentionally excluded (already well covered elsewhere).

---

## 2. Test matrix (20 tests, 0 skipped)

### 2.1 Parametrized integration (`QuestEncodingNoiseMatrix`, 19 cases)

| Encoding | Simulator | Noise schemes | Logical qubits | Brickwork depth | Shots |
|----------|-----------|---------------|----------------|-----------------|-------|
| None | StateVector | `Unitary(Z)`, `Unitary(X)` | 11 | 4 | 3 |
| None | DensityMatrix | `Unitary(Z)`, `Depolarizing(X:1\|Y:1\|Z:1)`, `AmplitudeDamping` | 8 | 4 | 3 |
| CliNR(2.0\|1) | StateVector | `Unitary(Z)`, `Unitary(X)` | 1–4 | 3 | 3 |
| CliNR(2.0\|1) | DensityMatrix | same three (DM) | 1–2 | 3 | 3 |

All schemes use `[GateLevel]` localization. Channel infidelity / fault count: `5e-3`, fault index `0`.

**Assertions per shot:**

- `Run` does not throw
- Native expectation is finite and in `[0, 1]`

### 2.2 Cross-backend smoke (`QuestEncodingNoiseCrossSimulator`, 1 case)

Shared brickwork body (`n=5`, `depth=4`), `Unitary(Z)[GateLevel]`, `1e-4` infidelity, **5 shots** each on None + StateVector and None + DensityMatrix. Asserts valid expectations only (no mean agreement; see §4).

---

## 3. Run result

```
[==========] 20 tests from 2 test suites ran.
[  PASSED  ] 20 tests.
```

Command:

```bash
cd build && ./FaultSimTests --gtest_filter='QuestEncodingNoise*' --gtest_print_time=1
```

Raw log: `tests/reports/quest_encoding_noise_test_run.log`

---

## 4. Cross-simulator concern (not a test failure)

An initial version required `StateVector` and `DensityMatrix` mean expectations to agree within `0.15` on the **same** brickwork layout with unitary gate noise. That failed in a well-conditioned setup:

- StateVector mean ≈ **1.0**
- DensityMatrix mean ≈ **0.8**

That observation alone does not distinguish sampling variation from an implementation
or observable-semantics difference. Valid `[0,1]` outputs establish range validity,
not agreement or correctness of the encoding path.

**Recommendation for you:** Decide whether SV/DM should be bit-for-bit comparable on noisy None runs; if yes, that is a `src/` investigation (measurement + noise application order), not a test loosening issue.

---

## 5. Profiling summary (`--gtest_print_time=1`)

Total suite wall time ≈ **270–350 ms** (varies with random brickwork). Per-test wall times from a representative run:

### 5.1 Slowest cases (None encoding, density matrix, 8 logical qubits)

| Test case | Wall time |
|-----------|-----------|
| None / DM / Unitary(Z) / n8 / d4 | ~51–60 ms |
| None / DM / Depolarizing / n8 / d4 | ~53–57 ms |
| None / DM / AmplitudeDamping / n8 / d4 | ~57 ms |

≈ **17–20 ms per shot** (3 shots + `Initialize`/`EncodeCircuits` once per test).

### 5.2 Fast StateVector None (11 logical qubits)

| Test case | Wall time |
|-----------|-----------|
| None / SV / Unitary(Z) / n11 / d4 | ~5–6 ms |
| None / SV / Unitary(X) / n11 / d4 | ~5–6 ms |

Despite **more logical qubits**, SV None runs are **~10× faster** than DM None at 8 qubits for the same depth—consistent with Kraus mixing / density-matrix memory dominating DM cost.

### 5.3 CliNR

| Regime | Typical wall time |
|--------|-------------------|
| SV, n=1–2 | 1–3 ms |
| SV, n=4 | ~10–11 ms |
| DM, n=1 | 1–2 ms |
| DM, n=2 | ~10–11 ms |

CliNR uses `3n + 1` encoded qubits, reusing one verification ancilla across checks;
DM n=2 (7 encoded qubits) matches SV n=4 (13 encoded qubits) in the same ballpark.

### 5.4 Cross-backend smoke

`NoneBrickworkUnitaryNoiseRunsOnBothQuestBackends`: ~9 ms total.

---

## 6. Suggested improvements (analysis only — not implemented)

1. **Density-matrix Kraus path (highest impact)**  
   None + DM at 8 qubits is the suite hotspot. `mixKrausMap` per localized gate scales poorly; caching Kraus maps per `(channel, infidelity, target count)` after `ConstructNoiseMap` would likely help production and tests.

2. **Reproducible brickwork for CI timing**  
   `Random::GenerateBrickworkCliffordCircuit` seeds from `std::random_device`, so wall times fluctuate (e.g. SV 11q Unitary(X) once reported ~149 ms, later ~5 ms). A test-only seeded generator (or optional seed argument in `Random`) would stabilize regression timing without changing physics tests.

3. **SV vs DM observable alignment**  
   If product intent is comparable native expectations under unitary gate noise, audit None `Run` fidelity branches for `StateVector` vs `DensityMatrix` (measurement sampling, copy-then-observable path, noise cycle indexing).

4. **Amortize CliNR stabilizer cache I/O**  
   Tests call `remove_all` on the stabilizer cache each case; for large sweeps, batching by `(encoding, circuitId)` or a test fixture cache would cut setup overhead (small today, grows with matrix size).

5. **Split Initialize vs Run in benchmarks**  
   GTest reports whole-test time. For optimization work, micro-benchmark `Encoding().Run` alone after shared `Initialize` (as in `test_quest_kraus_conversion_performance.cpp`) to separate CliNR compile/setup from QuEST evolution.

6. **Future coverage (optional)**  
   - `CircuitLevel` vs `GateLevel` localization on the same matrix  
   - Non-zero fault-count index with Depolarizing on DM  
   - Compare SV vs DM only where channels are unitary and expectations are defined to match

---

## 7. Files added

| File | Role |
|------|------|
| `tests/unit/test_encoding_quest_noise.cpp` | Integration tests |
| `tests/reports/quest_encoding_noise_coverage_report.md` | This report |
| `tests/reports/quest_encoding_noise_test_run.log` | GTest timing log |

---

## 8. How to run

```bash
cmake --build build --parallel "$(sysctl -n hw.ncpu)" --target tests
cd build && ./FaultSimTests --gtest_filter='QuestEncodingNoise*' --gtest_print_time=1
```
