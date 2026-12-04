//! JSON circuit-and-task format and its runner.
//!
//! This is the stable entry point for programs that drive lightsim-quantum
//! without linking it (the gamma desktop app, scripts, the CLI): a document
//! names a circuit, the frequencies to evaluate it at, and a list of tasks;
//! [`run`] executes them and returns a result document, reporting progress
//! through a callback. The format is specified in `docs/reference/json-spec.md`.
//!
//! ```json
//! {
//!   "format": "lightsim-quantum/1",
//!   "circuit": {"kind": "modes", "modes": 2,
//!               "elements": [{"modes": [0, 1], "model": "beam_splitter", "cross": 0.5}]},
//!   "wavelengths": [1.55e-6],
//!   "tasks": [{"type": "distribution", "input": [1, 1]}]
//! }
//! ```

use crate::circuit::{C0, Circuit, Component, Model, read_sparameters};
use crate::fock::{Channel, Ket, Mask};
use crate::gaussian::Gaussian;
use crate::spectral::{Grid, GridCircuit, Photon, Photons};
use crate::{C64, Error, Mat, Result};
use serde_json::{Value, json};

/// Format identifier written into results.
pub const FORMAT: &str = "lightsim-quantum/1";

/// A progress event.
#[derive(Clone, Debug)]
pub struct Progress {
    /// Task index (0-based).
    pub task: usize,
    /// Number of tasks.
    pub tasks: usize,
    /// Fraction of the whole run done, in [0, 1].
    pub fraction: f64,
    pub message: String,
}

fn err(msg: impl Into<String>) -> Error {
    Error::Invalid(msg.into())
}

/// Replace `{"model": "file", "path": ...}` components by the tables they
/// name (paths relative to `base`).
pub fn resolve_files(v: &mut Value, base: &std::path::Path) -> Result<()> {
    match v {
        Value::Object(map) => {
            if map.get("model").and_then(|m| m.as_str()) == Some("file") {
                let p = map
                    .get("path")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| err("file component needs a path"))?;
                let full = base.join(p);
                let model = read_sparameters(full.to_str().unwrap_or(p))?;
                let mut mv = serde_json::to_value(Component::from(model))?;
                // keep explicit inputs/outputs and placement keys
                for k in ["inputs", "outputs", "modes"] {
                    if let Some(x) = map.get(k) {
                        mv[k] = x.clone();
                    }
                }
                *v = mv;
                return Ok(());
            }
            for (_, x) in map.iter_mut() {
                resolve_files(x, base)?;
            }
        }
        Value::Array(a) => {
            for x in a.iter_mut() {
                resolve_files(x, base)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Parse a circuit description.
pub fn parse_circuit(v: &Value) -> Result<Circuit> {
    let mut v = v.clone();
    // netlist connection/port pairs may be given as objects
    if v.get("kind").and_then(|k| k.as_str()) == Some("netlist")
        && let Some(ports) = v.get("ports").cloned()
        && let Some(obj) = ports.as_object()
    {
        v["ports"] = Value::Array(obj.iter().map(|(k, x)| json!([k, x])).collect());
    }
    Ok(serde_json::from_value(v)?)
}

fn frequencies(doc: &Value) -> Result<Vec<f64>> {
    if let Some(f) = doc.get("frequencies") {
        return Ok(serde_json::from_value(f.clone())?);
    }
    if let Some(f) = doc.get("frequency") {
        return Ok(vec![
            f.as_f64()
                .ok_or_else(|| err("frequency must be a number"))?,
        ]);
    }
    if let Some(w) = doc.get("wavelengths") {
        let w: Vec<f64> = serde_json::from_value(w.clone())?;
        return Ok(w.iter().map(|l| C0 / l).collect());
    }
    if let Some(w) = doc.get("wavelength") {
        return Ok(vec![
            C0 / w
                .as_f64()
                .ok_or_else(|| err("wavelength must be a number"))?,
        ]);
    }
    Ok(vec![C0 / 1.55e-6])
}

/// Complex number from `[re, im]`, `{"re", "im"}`, `{"abs", "phase"}` or a real.
pub fn cnum(v: &Value) -> Result<C64> {
    match v {
        Value::Number(n) => Ok(C64::new(n.as_f64().unwrap(), 0.0)),
        Value::Array(a) if a.len() == 2 => Ok(C64::new(
            a[0].as_f64().unwrap_or(0.0),
            a[1].as_f64().unwrap_or(0.0),
        )),
        Value::Object(o) if o.contains_key("re") => Ok(C64::new(
            o["re"].as_f64().unwrap_or(0.0),
            o.get("im").and_then(|x| x.as_f64()).unwrap_or(0.0),
        )),
        Value::Object(o) if o.contains_key("abs") => Ok(C64::from_polar(
            o["abs"].as_f64().unwrap_or(0.0),
            o.get("phase").and_then(|x| x.as_f64()).unwrap_or(0.0),
        )),
        _ => Err(err(format!("not a complex number: {v}"))),
    }
}

fn mat_json(m: &Mat) -> Value {
    let (re, im) = crate::circuit::cmat::to_raw(m);
    json!({"re": re, "im": im})
}

/// Parse a ket: an occupation list `[1, 0, 1]`, or a list of
/// `{"occupation": [...], "amplitude": c}` terms, or qINTERCONNECT's
/// dictionary form `{"1,0": [abs, phase]}` given as an object with
/// comma-separated keys (polar amplitudes).
pub fn parse_ket(v: &Value, modes: usize) -> Result<Ket> {
    match v {
        Value::Array(a) if a.iter().all(|x| x.is_u64()) => {
            let c: Vec<usize> = a.iter().map(|x| x.as_u64().unwrap() as usize).collect();
            if c.len() != modes {
                return Err(err(format!(
                    "occupation has {} modes, circuit has {modes}",
                    c.len()
                )));
            }
            Ok(Ket::basis(&c))
        }
        Value::Array(a) => {
            let mut k = Ket::new(modes);
            for t in a {
                let c: Vec<usize> = serde_json::from_value(
                    t.get("occupation")
                        .cloned()
                        .ok_or_else(|| err("ket term needs occupation"))?,
                )?;
                let amp = cnum(t.get("amplitude").unwrap_or(&json!(1.0)))?;
                if c.len() != modes {
                    return Err(err("ket term has the wrong number of modes"));
                }
                k.add(&c, amp);
            }
            Ok(k.normalized())
        }
        Value::Object(o) => {
            let mut k = Ket::new(modes);
            for (key, val) in o {
                let c: Vec<usize> = key
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .trim_matches(|ch| ch == '(' || ch == ')')
                            .parse::<usize>()
                    })
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| err(format!("bad ket key {key}")))?;
                let a = val
                    .as_array()
                    .ok_or_else(|| err("ket amplitude must be [abs, phase]"))?;
                let amp = C64::from_polar(
                    a[0].as_f64().unwrap_or(0.0),
                    a.get(1).and_then(|x| x.as_f64()).unwrap_or(0.0),
                );
                if c.len() != modes {
                    return Err(err("ket key has the wrong number of modes"));
                }
                k.add(&c, amp);
            }
            Ok(k.normalized())
        }
        _ => Err(err("unrecognised ket")),
    }
}

/// Parse measurement channels: a per-mode list of qINTERCONNECT codes /
/// mask objects, or a list of `{"modes": [...], "mask": ...}` channels.
pub fn parse_channels(v: &Value) -> Result<Vec<Channel>> {
    let a = v.as_array().ok_or_else(|| err("measure must be a list"))?;
    let mut out = vec![];
    for (m, x) in a.iter().enumerate() {
        if let Some(code) = x.as_i64() {
            out.push(Channel {
                modes: vec![m],
                mask: Mask::from_code(code),
            });
        } else if x.get("modes").is_some() {
            out.push(serde_json::from_value(x.clone())?);
        } else if let Some(s) = x.as_str() {
            out.push(Channel {
                modes: vec![m],
                mask: if s == "keep" { Mask::Keep } else { Mask::Trace },
            });
        } else {
            out.push(Channel {
                modes: vec![m],
                mask: serde_json::from_value(x.clone())?,
            });
        }
    }
    Ok(out)
}

fn density_json(d: &crate::fock::Density) -> Value {
    json!({"basis": d.basis, "rho": mat_json(&d.rho)})
}

fn grid_of(v: &Value, f0: f64) -> Result<Grid> {
    let n = v.get("points").and_then(|x| x.as_u64()).unwrap_or(201) as usize;
    let span = v
        .get("span")
        .and_then(|x| x.as_f64())
        .ok_or_else(|| err("grid needs span (Hz)"))?;
    let c = v.get("center").and_then(|x| x.as_f64()).unwrap_or(f0);
    Ok(Grid::uniform(c, span, n))
}

fn photon_of(v: &Value, grid: &Grid, f0: f64) -> Result<Photon> {
    let mode = v
        .get("mode")
        .and_then(|x| x.as_u64())
        .ok_or_else(|| err("photon needs mode"))? as usize;
    let fc = v.get("center").and_then(|x| x.as_f64()).unwrap_or(f0);
    let tau = v.get("delay").and_then(|x| x.as_f64()).unwrap_or(0.0);
    match v
        .get("shape")
        .and_then(|x| x.as_str())
        .unwrap_or("gaussian")
    {
        "gaussian" => Ok(Photon::gaussian(
            mode,
            grid,
            fc,
            v.get("sigma")
                .and_then(|x| x.as_f64())
                .ok_or_else(|| err("gaussian photon needs sigma (Hz)"))?,
            tau,
        )),
        "lorentzian" => Ok(Photon::lorentzian(
            mode,
            grid,
            fc,
            v.get("fwhm")
                .and_then(|x| x.as_f64())
                .ok_or_else(|| err("lorentzian photon needs fwhm (Hz)"))?,
            tau,
        )),
        "emitter" => {
            let e: crate::sources::Emitter = serde_json::from_value(
                v.get("emitter")
                    .cloned()
                    .ok_or_else(|| err("emitter photon needs emitter"))?,
            )?;
            Ok(e.photon(mode, grid, 400))
        }
        "amplitudes" => {
            let a: Vec<C64> = v
                .get("amplitudes")
                .and_then(|x| x.as_array())
                .ok_or_else(|| err("amplitudes needed"))?
                .iter()
                .map(cnum)
                .collect::<Result<_>>()?;
            Ok(Photon::pure(mode, a, grid))
        }
        s => Err(err(format!("unknown photon shape {s}"))),
    }
}

fn gaussian_state(v: &Value, circuit: &Circuit, f: f64) -> Result<Gaussian> {
    let m = circuit.n_inputs();
    let mut g = Gaussian::vacuum(m);
    let ops = v
        .as_array()
        .ok_or_else(|| err("gaussian state must be a list of operations"))?;
    for op in ops {
        let name = op
            .get("op")
            .and_then(|x| x.as_str())
            .ok_or_else(|| err("operation needs op"))?;
        let gm = |k: &str| {
            op.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| err(format!("{name} needs {k}")))
        };
        let gf = |k: &str, d: f64| op.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        match name {
            "squeeze" => {
                g.squeeze(gm("mode")?, gf("r", 0.0), gf("phi", 0.0));
            }
            "two_mode_squeeze" => {
                g.two_mode_squeeze(gm("mode")?, gm("mode2")?, gf("r", 0.0), gf("phi", 0.0));
            }
            "displace" => {
                g.displace(gm("mode")?, cnum(op.get("alpha").unwrap_or(&json!(0.0)))?);
            }
            "thermal" => {
                let i = gm("mode")?;
                let n = gf("nbar", 0.0);
                g.cov[(i, i)] = 2.0 * n + 1.0;
                g.cov[(i + m, i + m)] = 2.0 * n + 1.0;
            }
            "loss" => {
                g.loss(gm("mode")?, gf("transmission", 1.0));
            }
            "circuit" => {
                let t = circuit.transfer(f)?;
                let modes: Vec<usize> = (0..m).collect();
                g.passive(&modes, &t, gf("n_env", 0.0))?;
            }
            s => return Err(err(format!("unknown gaussian operation {s}"))),
        }
    }
    Ok(g)
}

/// Run one task at one frequency.
pub fn run_task(task: &Value, circuit: &Circuit, f: f64) -> Result<Value> {
    let ty = task
        .get("type")
        .and_then(|x| x.as_str())
        .ok_or_else(|| err("task needs a type"))?;
    let tol = task
        .get("tolerance")
        .and_then(|x| x.as_f64())
        .unwrap_or(1e-12);
    let mut out = json!({"type": ty, "frequency": f, "wavelength": C0 / f});
    match ty {
        "transfer" => {
            let t = circuit.transfer(f)?;
            out["matrix"] = mat_json(&t);
            out["unitarity_error"] = json!(crate::linalg::unitarity_error(&t));
            out["transmission"] = json!(crate::linalg::column_transmission(&t));
        }
        "distribution" => {
            let t = circuit.transfer(f)?;
            let s: Vec<usize> = serde_json::from_value(
                task.get("input")
                    .cloned()
                    .ok_or_else(|| err("distribution needs input"))?,
            )?;
            let d = crate::fock::distribution(&t, &s, tol)?;
            out["outcomes"] = json!(
                d.iter()
                    .map(|(c, p)| json!({"occupation": c, "probability": p}))
                    .collect::<Vec<_>>()
            );
        }
        "fock" => {
            let t = circuit.transfer(f)?;
            let ket = parse_ket(
                task.get("input").ok_or_else(|| err("fock needs input"))?,
                t.ncols(),
            )?;
            let channels = match task.get("measure") {
                Some(v) => parse_channels(v)?,
                None => (0..t.nrows())
                    .map(|m| Channel {
                        modes: vec![m],
                        mask: Mask::Keep,
                    })
                    .collect(),
            };
            let kept = channels
                .iter()
                .filter(|c| c.mask == Mask::Keep)
                .map(|c| c.modes.len())
                .sum::<usize>();
            let expected = match task.get("expected") {
                Some(v) => Some(parse_ket(v, kept)?),
                None => None,
            };
            let r = crate::fock::solve(&t, &ket.density(), &channels, expected.as_ref())?;
            out["probability_of_success"] = json!(r.probability_of_success);
            out["fidelity"] = json!(r.fidelity);
            out["root_fidelity"] = json!(r.root_fidelity);
            out["state"] = density_json(&r.state);
        }
        "spectral" | "hom" => {
            let grid = grid_of(
                task.get("grid")
                    .ok_or_else(|| err("spectral task needs grid"))?,
                f,
            )?;
            let photons: Vec<Photon> = task
                .get("photons")
                .and_then(|x| x.as_array())
                .ok_or_else(|| err("spectral task needs photons"))?
                .iter()
                .map(|p| photon_of(p, &grid, f))
                .collect::<Result<_>>()?;
            let gc = GridCircuit::new(circuit, &grid, f)?;
            if ty == "hom" {
                if photons.len() != 2 {
                    return Err(err("hom needs two photons"));
                }
                let h = crate::spectral::hom(&grid, &photons[0], &photons[1], &gc)?;
                out["coincidence"] = json!(h.coincidence);
                out["coincidence_distinguishable"] = json!(h.coincidence_distinguishable);
                out["visibility"] = json!(h.visibility);
                out["overlap"] = json!(crate::spectral::overlap(&photons[0], &photons[1], &grid));
            } else {
                let ph = Photons { grid, photons };
                let d = crate::spectral::distribution(&ph, &gc, tol)?;
                out["outcomes"] = json!(
                    d.iter()
                        .map(|(c, p)| json!({"occupation": c, "probability": p}))
                        .collect::<Vec<_>>()
                );
            }
        }
        "gaussian" => {
            let g = gaussian_state(
                task.get("state")
                    .ok_or_else(|| err("gaussian task needs state"))?,
                circuit,
                f,
            )?;
            out["mean_photons"] = json!(g.mean_photons());
            let cv = g.photon_covariance();
            out["photon_covariance"] = json!(
                (0..g.m)
                    .map(|i| (0..g.m).map(|j| cv[(i, j)]).collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            );
            if task
                .get("covariance")
                .and_then(|x| x.as_bool())
                .unwrap_or(false)
            {
                out["covariance"] = json!(
                    (0..2 * g.m)
                        .map(|i| (0..2 * g.m).map(|j| g.cov[(i, j)]).collect::<Vec<_>>())
                        .collect::<Vec<_>>()
                );
                out["means"] = json!(g.means.iter().copied().collect::<Vec<_>>());
            }
            let eta = task
                .get("detector_efficiency")
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0);
            let mut gd = g.clone();
            if eta < 1.0 {
                for i in 0..gd.m {
                    gd.loss(i, eta);
                }
            }
            if let Some(p) = task.get("pnr") {
                let pats: Vec<Vec<usize>> = serde_json::from_value(p.clone())?;
                out["pnr"] = json!(
                    pats.iter()
                        .map(|n| Ok(json!({"pattern": n, "probability": gd.pnr_probability(n)?})))
                        .collect::<Result<Vec<_>>>()?
                );
            }
            if let Some(th) = task.get("threshold") {
                let dark: Option<Vec<f64>> = task
                    .get("dark")
                    .map(|d| serde_json::from_value(d.clone()))
                    .transpose()?;
                if th.as_str() == Some("all") {
                    let d = gd.threshold_distribution(dark.as_deref());
                    out["threshold"] = json!(d.iter().map(|(c, p)| json!({"clicks": c.iter().map(|&x| x as u8).collect::<Vec<_>>(), "probability": p})).collect::<Vec<_>>());
                    out["click_numbers"] = json!(gd.click_number_distribution(dark.as_deref()));
                } else {
                    let pats: Vec<Vec<u8>> = serde_json::from_value(th.clone())?;
                    out["threshold"] = json!(pats.iter().map(|c| { let b: Vec<bool> = c.iter().map(|&x| x != 0).collect(); json!({"clicks": c, "probability": gd.threshold_probability(&b, dark.as_deref())}) }).collect::<Vec<_>>());
                }
            }
            if let Some(h) = task.get("homodyne") {
                let i = h.get("mode").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let th = h.get("angle").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let (mean, var) = g.homodyne_stats(i, th);
                out["homodyne"] = json!({"mode": i, "angle": th, "mean": mean, "variance": var, "variance_db": 10.0 * var.log10()});
            }
        }
        "gate" => {
            let gate = match task.get("gate") {
                Some(Value::String(s)) => builtin_gate(s)?,
                Some(v) => serde_json::from_value(v.clone())?,
                None => return Err(err("gate task needs gate")),
            };
            let r = crate::gates::characterise(&gate)?;
            out["name"] = json!(r.name);
            out["success_probability"] = json!(r.success_probability);
            out["success_per_input"] = json!(r.success_per_input);
            out["process_fidelity"] = json!(r.process_fidelity);
            out["average_fidelity"] = json!(r.average_fidelity);
            out["ptm"] = json!(r.ptm);
        }
        "ring_source" => {
            let ring: crate::sources::RingSfwm = serde_json::from_value(
                task.get("ring")
                    .cloned()
                    .ok_or_else(|| err("ring_source needs ring"))?,
            )?;
            let pulse: crate::sources::Pulse = serde_json::from_value(
                task.get("pulse")
                    .cloned()
                    .ok_or_else(|| err("ring_source needs pulse"))?,
            )?;
            let n = task.get("points").and_then(|x| x.as_u64()).unwrap_or(101) as usize;
            let span = task
                .get("span_linewidths")
                .and_then(|x| x.as_f64())
                .unwrap_or(12.0);
            let jsa = ring.jsa(&pulse, n, span)?;
            let s = jsa.schmidt();
            let eta_s = task
                .get("eta_signal")
                .and_then(|x| x.as_f64())
                .unwrap_or(ring.escape_signal);
            let eta_i = task
                .get("eta_idler")
                .and_then(|x| x.as_f64())
                .unwrap_or(ring.escape_idler);
            let h = crate::sources::heralded_statistics(&jsa, 6, eta_s, eta_i, 0.0, 0.0);
            out["mean_pairs"] = json!(jsa.mean_pairs);
            out["purity"] = json!(s.purity);
            out["schmidt_number"] = json!(s.k);
            out["schmidt_coefficients"] = json!(s.lambdas.iter().take(10).collect::<Vec<_>>());
            out["heralded"] = serde_json::to_value(&h)?;
            if task.get("jsa").and_then(|x| x.as_bool()).unwrap_or(false) {
                out["jsa"] = json!({"signal_frequencies": jsa.grid_s.freqs, "idler_frequencies": jsa.grid_i.freqs, "amplitude": mat_json(&jsa.amp)});
            }
        }
        "waveguide_source" => {
            let wg: crate::sources::WaveguideSpdc = serde_json::from_value(
                task.get("waveguide")
                    .cloned()
                    .ok_or_else(|| err("waveguide_source needs waveguide"))?,
            )?;
            out["pump_frequency"] = json!(wg.f_pump());
            out["poling_period"] = json!(wg.period.unwrap_or_else(|| wg.qpm_period()));
            out["qpm_period"] = json!(wg.qpm_period());
            out["bandwidth"] = json!(wg.bandwidth());
            out["walk_off"] = json!(wg.walk_off());
            out["pair_rate_per_watt"] = json!(wg.cw_pair_rate(1.0));
            if let Some(p) = task.get("power").and_then(|x| x.as_f64()) {
                out["pair_rate"] = json!(wg.cw_pair_rate(p));
            }
            if let Some(freqs) = task.get("spectrum").and_then(|x| x.as_array()) {
                // pairs per second and hertz for one watt, at the signal frequencies given
                let rate: Vec<f64> = freqs
                    .iter()
                    .filter_map(|f| f.as_f64())
                    .map(|f| wg.spectral_rate(1.0, f))
                    .collect();
                out["spectral_rate_per_watt"] = json!(rate);
            }
            if let Some(pulse) = task.get("pulse") {
                let pulse: crate::sources::Pulse = serde_json::from_value(pulse.clone())?;
                // by default the grids reach eight zeros of the pair spectrum on each side
                let wide = 16.0 * wg.bandwidth() / crate::sources::SINC2_FWHM;
                let span_s = task
                    .get("span_signal")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(wide);
                let span_i = task
                    .get("span_idler")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(wide);
                // and resolve the pump spectrum with a step of 0.45 of its width
                let fine =
                    (span_s.max(span_i) / (0.45 * pulse.spectral_width())).ceil() as usize + 1;
                let n = task
                    .get("points")
                    .and_then(|x| x.as_u64())
                    .map_or(fine.max(101), |n| n as usize);
                let jsa = wg.jsa(&pulse, n, span_s, span_i)?;
                let s = jsa.schmidt();
                let eta_s = task
                    .get("eta_signal")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1.0);
                let eta_i = task
                    .get("eta_idler")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(1.0);
                // The pairs of a waveguide spread over many Schmidt modes, with a long tail (the
                // phase matching is a sinc): by default the statistics keep the modes that hold
                // 95 % of the pairs, 120 at most, and the result says which share they hold.
                let weight = |k: usize| s.lambdas.iter().take(k).map(|l| l * l).sum::<f64>();
                let kmax = match task.get("schmidt_modes").and_then(|x| x.as_u64()) {
                    Some(k) => (k as usize).clamp(1, s.lambdas.len()),
                    None => (1..=s.lambdas.len().min(120))
                        .find(|&k| weight(k) >= 0.95)
                        .unwrap_or(s.lambdas.len().min(120)),
                };
                let h = crate::sources::heralded_statistics(&jsa, kmax, eta_s, eta_i, 0.0, 0.0);
                out["schmidt_modes"] = json!(kmax);
                out["schmidt_weight"] = json!(weight(kmax));
                out["mean_pairs"] = json!(jsa.mean_pairs);
                out["mean_pairs_quasi_cw"] = json!(wg.cw_pair_rate(1.0) * pulse.energy);
                out["purity"] = json!(s.purity);
                out["schmidt_number"] = json!(s.k);
                out["schmidt_coefficients"] = json!(s.lambdas.iter().take(10).collect::<Vec<_>>());
                out["heralded"] = serde_json::to_value(&h)?;
                if task.get("jsa").and_then(|x| x.as_bool()).unwrap_or(false) {
                    out["jsa"] = json!({"signal_frequencies": jsa.grid_s.freqs, "idler_frequencies": jsa.grid_i.freqs, "amplitude": mat_json(&jsa.amp)});
                }
            }
        }
        s => return Err(err(format!("unknown task type {s}"))),
    }
    if let Some(id) = task.get("id") {
        out["id"] = id.clone();
    }
    Ok(out)
}

/// A built-in gate by name.
pub fn builtin_gate(name: &str) -> Result<crate::gates::Gate> {
    use crate::gates::library::*;
    Ok(match name {
        "cnot" | "cnot_postselected" => cnot_postselected(None, None),
        "nls" => nls(),
        "fusion_type1" => fusion_type1(),
        "fusion_type2" | "bsm" => fusion_type2(None, None),
        s => {
            return Err(err(format!(
                "unknown gate {s}; built-ins: cnot_postselected, nls, fusion_type1, fusion_type2"
            )));
        }
    })
}

/// Run a document. `base` resolves relative file paths.
///
/// A top-level `"sweep"` (one object or a list) runs the document once per
/// point of the Cartesian grid of parameter values; each entry names a JSON
/// pointer into the document and its values, e.g.
/// `{"pointer": "/circuit/elements/0/cross", "values": [0.4, 0.5, 0.6]}`.
/// The result then holds `"sweep": [{"point": {pointer: value}, "results": [...]}]`.
pub fn run(
    doc: &Value,
    base: &std::path::Path,
    progress: &mut dyn FnMut(&Progress),
) -> Result<Value> {
    let Some(sw) = doc.get("sweep") else {
        return run_one(doc, base, progress, 0.0, 1.0);
    };
    let axes: Vec<(String, Vec<Value>)> = match sw {
        Value::Array(a) => a.iter().map(sweep_axis).collect::<Result<_>>()?,
        v => vec![sweep_axis(v)?],
    };
    let total: usize = axes.iter().map(|a| a.1.len()).product();
    if total == 0 {
        return Err(err("sweep with no values"));
    }
    let mut points = vec![];
    let mut idx = vec![0usize; axes.len()];
    for p in 0..total {
        let mut d = doc.clone();
        d.as_object_mut().unwrap().remove("sweep");
        let mut point = serde_json::Map::new();
        for (a, (ptr, vals)) in axes.iter().enumerate() {
            let slot = d.pointer_mut(ptr).ok_or_else(|| {
                err(format!(
                    "sweep pointer {ptr} does not exist in the document"
                ))
            })?;
            *slot = vals[idx[a]].clone();
            point.insert(ptr.clone(), vals[idx[a]].clone());
        }
        let r = run_one(
            &d,
            base,
            progress,
            p as f64 / total as f64,
            1.0 / total as f64,
        )?;
        points.push(json!({"point": point, "results": r["results"]}));
        // odometer over the axes (last axis fastest)
        for a in (0..axes.len()).rev() {
            idx[a] += 1;
            if idx[a] < axes[a].1.len() {
                break;
            }
            idx[a] = 0;
        }
    }
    Ok(json!({"format": FORMAT, "version": crate::VERSION, "sweep": points}))
}

fn sweep_axis(v: &Value) -> Result<(String, Vec<Value>)> {
    let ptr = v
        .get("pointer")
        .and_then(|x| x.as_str())
        .ok_or_else(|| err("sweep entry needs a JSON pointer"))?;
    let vals = v
        .get("values")
        .and_then(|x| x.as_array())
        .ok_or_else(|| err("sweep entry needs values"))?;
    Ok((ptr.to_string(), vals.clone()))
}

fn run_one(
    doc: &Value,
    base: &std::path::Path,
    progress: &mut dyn FnMut(&Progress),
    offset: f64,
    scale: f64,
) -> Result<Value> {
    let mut doc = doc.clone();
    resolve_files(&mut doc, base)?;
    let circuit = match doc.get("circuit") {
        Some(c) => parse_circuit(c)?,
        None => Circuit::Modes(crate::circuit::ModeCircuit::new(
            doc.get("modes").and_then(|x| x.as_u64()).unwrap_or(1) as usize,
        )),
    };
    let freqs = frequencies(&doc)?;
    let tasks = doc
        .get("tasks")
        .and_then(|x| x.as_array())
        .cloned()
        .unwrap_or_default();
    let total = (tasks.len() * freqs.len()).max(1);
    let mut results = vec![];
    let mut done = 0;
    for (ti, task) in tasks.iter().enumerate() {
        let mut per_f = vec![];
        for &f in &freqs {
            let t0 = std::time::Instant::now();
            let mut r = run_task(task, &circuit, f)?;
            r["seconds"] = json!(t0.elapsed().as_secs_f64());
            per_f.push(r);
            done += 1;
            progress(&Progress {
                task: ti,
                tasks: tasks.len(),
                fraction: offset + scale * done as f64 / total as f64,
                message: format!(
                    "task {} ({}) at {:.6} um",
                    ti,
                    task.get("type").and_then(|x| x.as_str()).unwrap_or("?"),
                    C0 / f * 1e6
                ),
            });
        }
        results.push(if per_f.len() == 1 {
            per_f.pop().unwrap()
        } else {
            let mut w = json!({"type": task.get("type"), "sweep": per_f});
            if let Some(id) = task.get("id") {
                w["id"] = id.clone();
            }
            w
        });
    }
    Ok(
        json!({"format": FORMAT, "version": crate::VERSION, "frequencies": freqs, "results": results}),
    )
}

/// Run a document given as a JSON string (no file references resolved
/// relative to anything but the working directory).
pub fn run_str(s: &str) -> Result<String> {
    let v: Value = serde_json::from_str(s)?;
    let r = run(&v, std::path::Path::new("."), &mut |_| {})?;
    Ok(serde_json::to_string(&r)?)
}

/// Built-in component names and their parameters (for user interfaces).
pub fn component_catalog() -> Value {
    let ex = |m: Model| serde_json::to_value(Component::from(m)).unwrap();
    json!([
        ex(Model::BeamSplitter {
            cross: 0.5,
            loss_db: 0.0,
            dcross_df: 0.0,
            f0: 0.0
        }),
        ex(Model::PhaseShifter {
            phase: 0.0,
            loss_db: 0.0
        }),
        ex(Model::Waveguide {
            length: 1e-4,
            neff: 2.4,
            ng: Some(4.2),
            loss_db_per_m: 200.0,
            f0: C0 / 1.55e-6
        }),
        ex(Model::Delay {
            tau: 1e-12,
            loss_db: 0.0
        }),
        ex(Model::Loss {
            transmission: Some(0.9),
            loss_db: None
        }),
        ex(Model::Mzi {
            theta: 0.785,
            phi: 0.0
        }),
        ex(Model::Crossing {
            loss_db: 0.2,
            crosstalk_db: -40.0
        }),
        ex(Model::RingAllPass {
            length: 1e-4,
            neff: 2.4,
            ng: Some(4.2),
            kappa2: 0.05,
            loss_db_per_m: 200.0,
            f0: C0 / 1.55e-6
        }),
        ex(Model::RingAddDrop {
            length: 1e-4,
            neff: 2.4,
            ng: Some(4.2),
            kappa2_in: 0.05,
            kappa2_drop: 0.05,
            loss_db_per_m: 200.0,
            f0: C0 / 1.55e-6
        }),
        ex(Model::RingResonance {
            f_res: C0 / 1.55e-6,
            q_loaded: 1e5,
            q_intrinsic: Some(1e6),
            escape: None,
            fsr: 200e9
        }),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hom_document() {
        let doc = json!({
            "circuit": {"kind": "modes", "modes": 2, "elements": [{"modes": [0, 1], "model": "beam_splitter", "cross": 0.5}]},
            "wavelength": 1.55e-6,
            "tasks": [
                {"type": "distribution", "input": [1, 1]},
                {"type": "fock", "input": {"1,1": [1.0, 0.0]}, "measure": [100, 200]},
                {"type": "gaussian", "state": [{"op": "squeeze", "mode": 0, "r": 0.5}, {"op": "circuit"}], "threshold": "all"},
                {"type": "gate", "gate": "cnot"}
            ]
        });
        let r = run(&doc, std::path::Path::new("."), &mut |_| {}).unwrap();
        let outs = r["results"][0]["outcomes"].as_array().unwrap();
        assert!(outs.iter().all(|o| o["occupation"] != json!([1, 1])));
        assert!(
            (r["results"][3]["success_probability"].as_f64().unwrap() - 1.0 / 9.0).abs() < 1e-12
        );
    }

    #[test]
    fn waveguide_source_document() {
        // the periodically poled waveguide of arXiv:2611.37921, a task without a circuit
        let c = crate::circuit::C0;
        let doc = json!({
            "tasks": [{
                "type": "waveguide_source",
                "waveguide": {
                    "f_signal": c / 790e-9, "f_idler": c / 1550e-9,
                    "n_pump": 1.977, "n_signal": 1.782, "n_idler": 1.543,
                    "ng_pump": 2.511, "ng_signal": 2.217, "ng_idler": 1.806,
                    "length": 3e-3, "d_eff": 17.2e-12, "area": 1.02e-12
                },
                "power": 35e-6,
                "spectrum": [c / 790e-9, c / 790e-9 + 108e9],
                "pulse": {"energy": 35e-15, "duration": 50e-12},
                "eta_signal": 0.126, "eta_idler": 0.0136
            }]
        });
        let r = run(&doc, std::path::Path::new("."), &mut |_| {}).unwrap();
        let t = &r["results"][0];
        let f = |k: &str| t[k].as_f64().unwrap();
        assert!(
            (f("poling_period") - 1.898e-6).abs() < 2e-9 && f("poling_period") == f("qpm_period")
        );
        assert!(
            (f("bandwidth") - 215.5e9).abs() < 1e9 && (f("walk_off") - 7.05e-12).abs() < 0.05e-12
        );
        assert!(
            (f("pair_rate") - 100e6).abs() < 2e6
                && (f("pair_rate") / f("pair_rate_per_watt") - 35e-6).abs() < 1e-12
        );
        let s = t["spectral_rate_per_watt"].as_array().unwrap();
        assert!((s[1].as_f64().unwrap() / s[0].as_f64().unwrap() - 0.5).abs() < 0.01);
        // a tenth of a pair per pulse; the herald is the idler, whose path loses the most
        assert!(
            (f("mean_pairs_quasi_cw") - 0.1).abs() < 0.002
                && f("mean_pairs") < f("mean_pairs_quasi_cw")
                && f("mean_pairs") > 0.98 * f("mean_pairs_quasi_cw")
        );
        assert!(f("schmidt_number") > 10.0);
        let h = &t["heralded"];
        // (a herald also coincides with the photon of another pair of the same pulse: the efficiency
        // of the signal path, 0.126, plus about a tenth of it at a tenth of a pair per pulse)
        let eff = h["heralding_efficiency"].as_f64().unwrap();
        assert!(eff > 0.126 && eff < 0.14, "{eff}");
        // the statistics hold the Schmidt modes with 95 % of the pairs
        let (modes, share) = (t["schmidt_modes"].as_u64().unwrap(), f("schmidt_weight"));
        assert!(
            modes > 24 && modes <= 120 && (0.95..0.96).contains(&share),
            "{modes} modes, {share}"
        );
        let heralds = h["p_herald"].as_f64().unwrap() / (0.0136 * f("mean_pairs") * share);
        assert!((heralds - 1.0).abs() < 0.01, "{heralds}");
    }

    #[test]
    fn parameter_sweep() {
        // HOM coincidence vs splitting ratio: (1 - 2R)^2
        let doc = json!({
            "circuit": {"kind": "modes", "modes": 2, "elements": [{"modes": [0, 1], "model": "beam_splitter", "cross": 0.5}]},
            "sweep": {"pointer": "/circuit/elements/0/cross", "values": [0.1, 0.3, 0.5]},
            "tasks": [{"type": "distribution", "input": [1, 1], "tolerance": -1.0}]
        });
        let r = run(&doc, std::path::Path::new("."), &mut |_| {}).unwrap();
        let pts = r["sweep"].as_array().unwrap();
        assert_eq!(pts.len(), 3);
        for p in pts {
            let rr = p["point"]["/circuit/elements/0/cross"].as_f64().unwrap();
            let pc = p["results"][0]["outcomes"]
                .as_array()
                .unwrap()
                .iter()
                .find(|o| o["occupation"] == json!([1, 1]))
                .unwrap()["probability"]
                .as_f64()
                .unwrap();
            assert!((pc - (1.0 - 2.0 * rr).powi(2)).abs() < 1e-12);
        }
    }
}
