# Rust API

`cargo doc -p lightsim-quantum --no-deps --open` builds the full reference from
the source documentation. The modules:

| module | contents |
|---|---|
| `linalg` | Hermitian functions, unitary dilation, Haar unitaries, characteristic polynomials and power traces, fidelity, `factorial`, `occupation_factorial`, deterministic RNG |
| `permanent` | `permanent`, `glynn`, `glynn_parallel`, `ryser`, `permanent_repeated`, `permanent_batch`, `expand` |
| `hafnian` | `hafnian`, `loop_hafnian`, `hafnian_repeated`, `torontonian` |
| `circuit` | `Model`, `Component`, `ModeCircuit`, `Netlist`, `Circuit`, `clements` / `Clements`, `read_sparameters`, `ring_from_resonance` |
| `fock` | `configs`, `amplitude`, `probability`, `slos_probabilities`, `slos_amplitudes`, `distribution`, `distribution_no_loss`, `distribution_permanents`, `Ket`, `Density`, `evolve`, `evolve_ket`, `Mask`, `Channel`, `measure`, `solve` |
| `spectral` | `Grid`, `Photon`, `Photons`, `GridCircuit`, `probability`, `distribution`, `overlap`, `hom` |
| `gaussian` | `Gaussian` (operations, statistics, measurements, fidelity), `squeezing_spectrum`, `RingSqueezer` |
| `sources` | `RingSfwm`, `WaveguideSpdc`, `Pulse`, `Jsa`, `Schmidt`, `heralded_statistics`, `spdc_waveguide`, `Emitter` |
| `detectors` | `Detector`, `Resolution`, `measured_rate`, `window_efficiency`, `erf` |
| `gates` | `Gate`, `Herald`, `characterise`, `apply`, `dual_rail_basis`, `dual_rail_ket`, `library` |
| `spec` | `run`, `run_str`, `run_task`, `parse_circuit`, `parse_ket`, `parse_channels`, `component_catalog`, `builtin_gate` |
| `validate` | `Suite`, `Case`, `Report`, `cpu_cases` (every group), `diff_cases`, `encoding_cases`, `run_cpu`; the cases live in `validate/{kernels,gaussian,devices,diff,encodings}.rs` |
| `distill` | `Circuit`, `Op`, `fifteen_to_one`, `rm15_encoder`, `Rates`, `analyse`, `Analysis`, `monte_carlo`, `fault_effect`, `tape_node` |
| `diff` | `Tape`, `Var`, `Grads`, `check_gradient`; `diff::gaussian`: `GState`, `squeeze`, `two_mode_squeeze`, `rotate`, `displace`, `interferometer`, `beamsplitter`, `passive`, `linear`, `loss`, `add_noise`, `reduce`, `homodyne`, `heterodyne`, `purity`, `overlap`, `fidelity`, `mean_photons`, `quadrature_variance`, `squeezing_db`, `bargmann_dm`, `bargmann_ket`, `pnr_probability`; `diff::fock`: `recurrence`, `fock_ket`, `fock_dm`, `herald_ket`, `herald_dm`, `heralded`, `ket_fidelity`, `dm_fidelity`, `loop_hafnian`, `permanent`, `transition_amplitudes`, `gate_figures`; `diff::lcg`: `GSum`, `from_kets`, `coherent`, `cat`, `squeezed_cat`, `gkp`, `gkp_peaks`, `tensor`, channels, `homodyne`, `reduce`, `norm`, `overlap`, `wigner`, `expect_exp`, `periodic_expectation`, `gkp_stabilizers`, `effective_squeezing_db`, `fock_dm`; `diff::gkp`: `parity_lcg`, `parity_gaussian`, `model_noise`, `pauli_error_1d`, `readout_plus`, `parity_series` |

`lightsim-quantum-cuda`: `Gpu` (`new`, `permanent`, `permanent_batch`,
`distribution`, `slos_probabilities`, `level_order`, `recurrence`,
`recurrence_grad`), `GpuRecurrence` and `use_for_recurrence` (the GPU backend
of `diff::fock::recurrence`), `heralded_value_and_grad`, `device_count`,
`device_name`, `validate_cases`, `bench`.

Example:

```rust
use lightsim_quantum::{circuit::{ModeCircuit, Model}, fock, gaussian::Gaussian};

let mut c = ModeCircuit::new(4);
c.bs(0, 1, 0.5).bs(2, 3, 0.5).add(&[1, 2], Model::Crossing { loss_db: 0.2, crosstalk_db: -40.0 });
let t = c.transfer(lightsim_quantum::circuit::C0 / 1.55e-6)?;
let d = fock::distribution(&t, &[1, 0, 0, 1], 1e-12)?;

let mut g = Gaussian::vacuum(4);
for i in 0..4 { g.squeeze(i, 0.5, 0.0); }
g.passive(&[0, 1, 2, 3], &t, 0.0)?;
let clicks = g.click_number_distribution(None);
```

Differentiable example (gradient of a heralded-state fidelity with respect to
a lossy transfer matrix):

```rust
use lightsim_quantum::diff::{Tape, fock::heralded, gaussian::{GState, squeeze, passive}};

let t = Tape::new();
let tm = t.var(transfer_matrix);                 // 3 x 3 complex, lossy
let (r, z) = (t.real(0.8), t.real(0.0));
let s = squeeze(&t, &GState::vacuum(&t, 3), 0, r, z)?;
let s = passive(&t, &s, &[0, 1, 2], tm, 0.0)?;
let h = heralded(&t, &s, &[(1, 1), (2, 0)], &target, &[10], false)?;
let g = t.grad(h.fidelity);
let d_tm = g.wrt(tm);                            // dF/dRe(T) + i dF/dIm(T)
let d_r = g.real(r);                             // dF/dr
```
