# API surface for the gamma desktop app

gamma (the SU3 Labs desktop app for designing and simulating photonic
integrated circuits) ships with lightsim. It can use `lightsim.quantum` in
three ways; all three see the same model (which runs on S-matrices from
lightsim's solvers or from files).

## 1. JSON + CLI (process boundary; recommended for the GUI)

* Write a `lightsim-quantum/1` document ([json-spec.md](json-spec.md)): the
  circuit (netlist or mode circuit, components from the built-in catalog or
  from S-parameter files that lightsim wrote), the frequencies, the tasks.
* Run `lightsim quantum run doc.json --stream` and read stdout line by line:
  `progress` events (`task`, `tasks`, `fraction`, `message`, `elapsed`) and one
  final `result` (or `error`) event.
* `lightsim quantum catalog` lists the built-in components with example
  parameters (for the component palette); `lightsim quantum info` reports
  threads and GPUs; `lightsim quantum validate --json out.json` is the
  self-test.

Stability: the `format` field names the version. Additive changes (new
models, task types, result keys) keep `lightsim-quantum/1`; a change that
breaks an existing document bumps it.

Example documents (run in CI): `examples/quantum/json/hom_dip.json` (netlist, HOM
dip as a sweep over the photon delay), `examples/quantum/json/mzi_netlist.json`
(lossy MZI netlist at three wavelengths: transfer matrix, two-photon
distribution, heralded state), `examples/quantum/json/gbs_threshold.json` (mode
circuit, squeezers, threshold and PNR statistics).

## 2. Rust (in-process, if gamma's backend is Rust)

Crate `lightsim-quantum` (no GPU dependency; `lightsim-quantum-cuda` adds the
GPU kernels):

| module | entry points |
|---|---|
| `spec` | `run(&Value, base_dir, &mut dyn FnMut(&Progress)) -> Result<Value>`, `run_str`, `component_catalog`, `parse_circuit` |
| `circuit` | `Model`, `Component`, `ModeCircuit` (`bs`, `ps`, `loss`, `matrix`, `add`, `add_circuit`, `transfer(f)`), `Netlist` (`s_matrix(f)`, `transfer(f)`), `Circuit`, `clements`, `Clements::to_circuit`, `read_sparameters`, `sparams_from_json` |
| `fock` | `amplitude`, `probability`, `distribution`, `distribution_no_loss`, `slos_probabilities`, `evolve`, `measure`, `solve`, `Ket`, `Density`, `Channel`, `Mask` |
| `spectral` | `Grid`, `Photon` (`gaussian`, `lorentzian`, `pure`, `mixed`), `Photons::from_gram`, `GridCircuit`, `probability`, `distribution`, `hom` |
| `gaussian` | `Gaussian` (ops, `pnr_probability`, `threshold_distribution`, `homodyne_*`, `heterodyne_*`, `fidelity`), `squeezing_spectrum`, `RingSqueezer` |
| `sources` | `RingSfwm::jsa`, `pairs_time_domain`, `cw_pair_rate`, `WaveguideSpdc` (`qpm_period`, `bandwidth`, `walk_off`, `spectral_rate`, `cw_pair_rate`, `jsa`), `spdc_waveguide`, `Jsa` (`schmidt`, `heralded_signal`, `gaussian_model`), `heralded_statistics`, `Emitter` |
| `detectors` | `Detector`, `Resolution`, `measured_rate`, `window_efficiency` |
| `gates` | `Gate`, `characterise`, `apply`, `library::*` |
| `permanent`, `hafnian` | `permanent`, `glynn`, `ryser`, `permanent_repeated`, `permanent_batch`, `hafnian`, `loop_hafnian`, `torontonian` |
| `validate` | `run_cpu`, `Suite` |

`lightsim-quantum-cuda`: `Gpu::new(ordinal)`, `permanent`, `permanent_batch`,
`distribution`, `slos_probabilities`, `device_count`, `device_name`.

## 3. Python (in-process, if gamma's backend is Python)

`import lightsim.quantum as lq`: `lq.run(doc_dict, progress=callable)` (the
same documents), circuit builders `lq.Circuit`, `lq.Netlist`,
`lq.table_from_sparams` (lightsim `write_sparameters` output to a table
component), `lq.ring_from_resonance`, numerical functions (`permanent`,
`hafnian`, `fock_distribution`, `gaussian_*`, `clements`, `dilate`) and,
in a CUDA build, `gpu_permanent`, `gpu_fock_distribution`, `gpu_devices`.
`lightsim.quantum.lightsim_bridge` calls lightsim when it is installed.

## What gamma should not depend on

Internal module layout beyond the table above, the order of outcomes inside
result lists (sort by occupation if needed), and timing fields.
