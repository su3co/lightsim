# JSON document format (`lightsim-quantum/1`)

The JSON document is the stable entry point for programs that drive
lightsim.quantum without linking it: the gamma desktop app, scripts and the
CLI. One document holds a circuit, the frequencies at which to evaluate it and
a list of tasks; the result document holds one result per task (a `sweep`
list when several frequencies are given).

```bash
lightsim quantum run spec.json -o result.json      # progress as JSON lines on stderr
lightsim quantum run spec.json --stream            # progress and result as JSON lines on stdout
```

The same document runs from Python (`lightsim.quantum.run(dict)`) and Rust
(`lightsim_quantum::spec::run(&serde_json::Value, base_dir, &mut progress)`).
Units are SI throughout: m, s, Hz, rad; losses in dB where the key says so.
Complex numbers are `[re, im]`; complex matrices are `{"re": rows, "im": rows}`.

## Top level

```text
{
  "format": "lightsim-quantum/1",
  "circuit": { ... },
  "wavelengths": [1.55e-6],
  "tasks": [ { "type": "...", ... } ]
}
```

| key | meaning |
|---|---|
| `circuit` | the circuit (below); optional for tasks that need none (`gate`, `ring_source`, `waveguide_source`) |
| `frequency` / `frequencies` | Hz; or `wavelength` / `wavelengths` in m; default 1550 nm |
| `tasks` | list of tasks, run in order, each at every frequency |

## Circuits

Every component is an N-port S-matrix `S(f)` with `b = S a` and the
`exp(-i omega t)` convention (propagation multiplies by `exp(+i beta L)`).
A circuit's quantum transfer matrix is `T = S[outputs, inputs]`.

### Components

A component is an object with `"model"` and its parameters, and optional
`"inputs"` / `"outputs"` port lists for forward use.

| model | ports (forward in → out) | parameters |
|---|---|---|
| `beam_splitter` | in0, in1 → out0, out1 | `cross` (power, default 0.5), `loss_db`, `dcross_df` (per Hz), `f0`; matrix `[[t, ik], [ik, t]]` |
| `phase_shifter` | in → out | `phase`, `loss_db` |
| `waveguide` | in → out | `length`, `neff`, `ng`, `loss_db_per_m`, `f0` |
| `delay` | in → out | `tau`, `loss_db` |
| `loss` | in → out | `transmission` (power) or `loss_db` |
| `mzi` | in0, in1 → out0, out1 | `theta`, `phi` (Clements: `[[e^{iφ}cosθ, −sinθ], [e^{iφ}sinθ, cosθ]]`) |
| `crossing` | in0, in1 → out0, out1 | `loss_db`, `crosstalk_db` |
| `ring_all_pass` | in → out | `length`, `neff`, `ng`, `kappa2`, `loss_db_per_m`, `f0` |
| `ring_add_drop` | in, add → through, drop | `length`, `neff`, `ng`, `kappa2_in`, `kappa2_drop`, `loss_db_per_m`, `f0` |
| `ring_resonance` | in → out | `f_res`, `q_loaded`, `fsr`, and `q_intrinsic` or `escape` |
| `transfer` | in0.. → out0.. | `matrix` (rows: outputs), reciprocal |
| `s_matrix` | named | `ports`, `matrix` |
| `table` | named | `ports`, `frequencies` (Hz), `matrices` (`{"re": [[[...]]], "im": ...}`), interpolated linearly, clamped at the ends |
| `file` | from the file | `path` (Touchstone `.sNp` or JSON, relative to the document); replaced by a `table` when the document is loaded |

`lightsim quantum catalog` prints every built-in with example parameters.
JSON S-parameter files may use lightsim's `write_sparameters` naming:
`{"wavelengths": [...], "o3@0,o1@0": {"re": [...], "im": [...]}, ...}`.

### Mode circuits

Components placed one after another on numbered modes (forward transfer;
reflections dropped):

```text
{"kind": "modes", "modes": 4, "elements": [
  {"modes": [0, 1], "model": "beam_splitter", "cross": 0.5},
  {"modes": [1], "model": "phase_shifter", "phase": 0.3},
  {"modes": [2, 3], "model": "file", "path": "coupler.json", "inputs": ["o1", "o2"], "outputs": ["o4", "o3"]},
  {"modes": [0, 1, 2, 3], "circuit": {"kind": "matrix", "matrix": {"re": [...], "im": [...]}}}
]}
```

### Netlists

```json
{"kind": "netlist",
 "instances": {"c": {"model": "beam_splitter", "cross": 0.1},
               "w": {"model": "waveguide", "length": 1e-4, "neff": 2.4, "ng": 4.2}},
 "connections": [["c.out1", "w.in"], ["w.out", "c.in1"]],
 "ports": [["i", "c.in0"], ["o", "c.out0"]],
 "inputs": ["i"], "outputs": ["o"]}
```

Connections are solved exactly: `S_ext = S_ee + S_ei G (1 − S_ii G)^-1 S_ie`.

### Fixed matrix

`{"kind": "matrix", "matrix": {"re": ..., "im": ...}}` (frequency independent).

## Tasks

Every task may carry an `"id"` (copied into its result) and a `"tolerance"`
(probabilities below it are dropped from lists; default 1e-12).

### `transfer`

Returns `matrix`, `unitarity_error`, `transmission` (per input).

### `distribution`

`{"type": "distribution", "input": [1, 1, 0, 0]}`: every detected output
occupation with its probability (`outcomes: [{"occupation", "probability"}]`),
lost photons summed over for lossy circuits.

### `fock`

qINTERCONNECT-style run: input state, circuit, measurement, fidelity.

```json
{"type": "fock",
 "input": {"0,1,0": [0.4, 0], "1,1,0": [0.1, 0], "2,1,0": [0.911, 0]},
 "measure": [100, 1, 0],
 "expected": {"0": [0.4, 0], "1": [0.1, 0], "2": [0.911, 3.14159]}}
```

* `input`: an occupation list, a list of `{"occupation", "amplitude"}`
  terms, or qINTERCONNECT's dictionary (keys are comma-separated occupations,
  values `[abs, phase]`); normalised.
* `measure`: per mode, `100` keep, `200` trace out, an integer `n` detect `n`
  photons; or `"keep"` / `"trace"` / `{"detect": {"n": 1, "detector":
  {...}}}`; or channels `{"modes": [0, 1], "mask": ...}` grouping
  modes behind one detector.
* `detector`: `{"efficiency": 0.9, "dark_mean": 1e-6, "resolution": {"type":
  "pnr" | "threshold" | "capped", "max": 2 | "multiplexed", "bins": 4}}`.

Returns `probability_of_success`, `fidelity` (squared), `root_fidelity`
(qINTERCONNECT's convention) and `state` (`basis`: occupations of the kept
modes; `rho`: density matrix).

### `spectral` and `hom`

Photons with spectra through the frequency-dependent circuit:

```json
{"type": "hom",
 "grid": {"span": 1e12, "points": 241},
 "photons": [{"mode": 0, "shape": "gaussian", "sigma": 50e9},
             {"mode": 1, "shape": "gaussian", "sigma": 50e9, "delay": 2e-12}]}
```

`grid`: `span` (Hz) and `points` around the task frequency (or `center`).
Photon `shape`: `gaussian` (`sigma`, rms intensity width in Hz), `lorentzian`
(`fwhm`), `emitter` (`emitter`: `{"f0", "t1", "gamma_star", "p1", "p2"}`),
`amplitudes` (one complex value per grid point); optional `center`, `delay`.
`spectral` returns `outcomes`; `hom` returns `coincidence`,
`coincidence_distinguishable`, `visibility`, `overlap`.

### `gaussian`

```json
{"type": "gaussian",
 "state": [{"op": "squeeze", "mode": 0, "r": 0.5, "phi": 0},
           {"op": "two_mode_squeeze", "mode": 1, "mode2": 2, "r": 0.3},
           {"op": "displace", "mode": 3, "alpha": [0.2, 0.1]},
           {"op": "thermal", "mode": 3, "nbar": 0.01},
           {"op": "loss", "mode": 0, "transmission": 0.9},
           {"op": "circuit"}],
 "pnr": [[1, 1, 0, 0]], "threshold": "all", "dark": [1e-5, 1e-5, 1e-5, 1e-5],
 "detector_efficiency": 0.9, "homodyne": {"mode": 0, "angle": 0}, "covariance": true}
```

`{"op": "circuit"}` applies the circuit's transfer matrix at the task
frequency (lossy allowed). Returns `mean_photons`, `photon_covariance`, and as
requested `pnr`, `threshold` (all patterns or the listed ones),
`click_numbers`, `homodyne` (`mean`, `variance`, `variance_db`), `covariance`,
`means` (xxpp ordering, vacuum covariance = identity).

### `gate`

`{"type": "gate", "gate": "cnot_postselected"}` (also `nls`, `fusion_type1`,
`fusion_type2`), or a full gate object (transfer matrix, logical bases,
ancillas, herald patterns with corrections, detectors, target; see
`lightsim_quantum::gates::Gate`). Returns `success_probability`,
`success_per_input`, `process_fidelity`, `average_fidelity`, `ptm`.

### `ring_source`

```json
{"type": "ring_source",
 "ring": {"f_pump": 1.934e14, "f_signal": 1.936e14, "f_idler": 1.932e14,
          "q_pump": 1e6, "q_signal": 1e6, "q_idler": 1e6,
          "escape_pump": 0.6, "escape_signal": 0.6, "escape_idler": 0.6,
          "length": 6.3e-4, "ng": 2.1, "gamma": 1.0},
 "pulse": {"energy": 1e-12, "duration": 5e-12, "detuning": 0},
 "points": 121, "span_linewidths": 16, "jsa": false}
```

Returns `mean_pairs`, `purity`, `schmidt_number`, `schmidt_coefficients`,
`heralded` (herald and coincidence probabilities, heralding efficiency,
heralded and marginal g2) and, with `"jsa": true`, the JSA on its grids.

### `waveguide_source`

```json
{"type": "waveguide_source",
 "waveguide": {"f_signal": 3.795e14, "f_idler": 1.934e14,
               "n_pump": 1.977, "n_signal": 1.782, "n_idler": 1.543,
               "ng_pump": 2.511, "ng_signal": 2.217, "ng_idler": 1.806,
               "length": 3e-3, "d_eff": 17.2e-12, "area": 1.02e-12},
 "power": 35e-6,
 "pulse": {"energy": 35e-15, "duration": 50e-12},
 "eta_signal": 0.126, "eta_idler": 0.0136}
```

Spontaneous parametric down-conversion in a quasi-phase-matched waveguide
(see [Sources](../guide/sources.md)); the pump is at `f_signal + f_idler`,
`period` in `waveguide` sets a poling period other than the phase-matched
one. Always returns `pump_frequency`, `poling_period`, `qpm_period`,
`bandwidth` (Hz), `walk_off` (s) and `pair_rate_per_watt`; with `power` (W)
the `pair_rate` of a continuous-wave pump; with `spectrum`, a list of signal
frequencies, the `spectral_rate_per_watt` there (pairs per second, hertz and
watt); with `pulse`, `mean_pairs` per pulse, `mean_pairs_quasi_cw` (the
continuous-wave rate per watt times the energy), `purity`, `schmidt_number`,
`schmidt_coefficients`, `heralded` with the arm efficiencies `eta_signal`
and `eta_idler`, the number of Schmidt modes kept for it and the share of
the pairs they hold (`schmidt_modes`, `schmidt_weight`), and, with
`"jsa": true`, the JSA. `points`, `span_signal` and `span_idler` (Hz) set
the JSA grids; by default they reach eight zeros of the pair spectrum on
each side and resolve the pump.

## Sweeps

A top-level `sweep` runs the document once per point of a Cartesian grid of
parameter values; each axis is a JSON pointer into the document and a list of
values (any JSON values, so whole components or matrices can be swept, and a
fabrication Monte Carlo is a list of sampled values):

```text
"sweep": [{"pointer": "/circuit/elements/0/cross", "values": [0.45, 0.5, 0.55]},
          {"pointer": "/circuit/elements/1/phase", "values": [0, 1.5708]}]
```

The result is `{"format", "version", "sweep": [{"point": {pointer: value},
"results": [...]}]}`, last axis fastest; progress covers the whole sweep.

## Results

```text
{"format": "lightsim-quantum/1", "version": "0.1.0", "frequencies": [...],
 "results": [ {"type": "...", "frequency": ..., "wavelength": ..., "seconds": ..., ...} ]}
```

## Streaming

`run --stream` writes one JSON object per line on stdout:

```text
{"event": "progress", "task": 0, "tasks": 3, "fraction": 0.333, "message": "task 0 (distribution) at 1.550000 um", "elapsed": 0.01}
...
{"event": "result", "result": { ...result document... }}
```

or `{"event": "error", "message": "..."}` (and exit status 1). Without
`--stream`, progress lines go to stderr and the result to stdout or `-o`.
