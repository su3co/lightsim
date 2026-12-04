//! Photon sources.
//!
//! * Heralded pair sources: the joint spectral amplitude (JSA) of
//!   spontaneous four-wave mixing in a microring, computed from the pump
//!   pulse and the ring's resonances (frequencies, loaded Q and escape
//!   efficiencies, which lightsim's harmonic inversion gives), with the pair
//!   number per pulse in absolute terms from the waveguide nonlinearity; and
//!   of spontaneous parametric down-conversion in a quasi-phase-matched
//!   waveguide ([`WaveguideSpdc`]: poling period, bandwidth, pair rate and
//!   pair number per pulse in absolute terms from the guided modes, the
//!   nonlinear coefficient and the overlap area of the modes;
//!   [`spdc_waveguide`] gives the shape alone). From the JSA:
//!   Schmidt decomposition, purity, heralded single-photon spectral states
//!   (for interference with [`crate::spectral`]), heralding efficiency, and
//!   multi-pair statistics through a Gaussian (two-mode-squeezed Schmidt
//!   mode) model: heralded `g2`, herald and coincidence probabilities.
//! * Quantum-dot-like single-photon emitters: radiative lifetime and pure
//!   dephasing give the photon's spectral density matrix (indistinguishability
//!   `T2 / 2 T1`), and a two-photon admixture gives `g2`.
//!
//! Units: frequencies in Hz (grids), rates in rad/s where named `kappa`.

use crate::gaussian::Gaussian;
use crate::linalg::hermitian_eig;
use crate::spectral::{Grid, Photon};
use crate::{C64, Error, Mat, Result};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

const ZERO: C64 = C64::new(0.0, 0.0);

/// Reduced Planck constant (J s).
pub const HBAR: f64 = 1.054_571_817e-34;
/// Vacuum permittivity (F/m).
pub const EPS0: f64 = 8.854_187_812_8e-12;
/// Full width at half maximum of `sinc^2(pi u)` in `u`.
pub const SINC2_FWHM: f64 = 0.885_892_941_378_9;

/// A joint spectral amplitude on signal and idler grids: `amp[(i, j)]` at
/// `(grid_s.freqs[i], grid_i.freqs[j])`, normalised so that
/// `sum |amp|^2 w_s w_i = 1`, with the mean pair number `mean_pairs`
/// carried separately (first order in the nonlinearity).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Jsa {
    pub grid_s: Grid,
    pub grid_i: Grid,
    #[serde(with = "crate::circuit::cmat")]
    pub amp: Mat,
    pub mean_pairs: f64,
}

/// Schmidt decomposition of a JSA.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Schmidt {
    /// Schmidt coefficients `lambda_k` (sum of squares 1), descending.
    pub lambdas: Vec<f64>,
    /// Purity of the heralded photon, `sum lambda^4`.
    pub purity: f64,
    /// Schmidt number `1 / purity`.
    pub k: f64,
}

impl Jsa {
    fn weighted(&self) -> Mat {
        let (ws, wi) = (&self.grid_s.weights, &self.grid_i.weights);
        Mat::from_fn(self.amp.nrows(), self.amp.ncols(), |i, j| {
            self.amp[(i, j)] * (ws[i] * wi[j]).sqrt()
        })
    }

    /// Schmidt decomposition (SVD of the quadrature-weighted JSA).
    pub fn schmidt(&self) -> Schmidt {
        let mut s = crate::linalg::singular_values(&self.weighted());
        let n: f64 = s.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in s.iter_mut() {
            *x /= n;
        }
        let purity: f64 = s.iter().map(|x| x.powi(4)).sum();
        Schmidt {
            lambdas: s,
            purity,
            k: 1.0 / purity,
        }
    }

    /// Spectral state of the signal photon heralded by a click of an idler
    /// detector behind a filter with power transmission `filter_i` per idler
    /// grid point (`None` = no filter), entering spatial mode `mode`.
    pub fn heralded_signal(&self, mode: usize, filter_i: Option<&[f64]>) -> Photon {
        let ns = self.amp.nrows();
        let ni = self.amp.ncols();
        let fi = |j: usize| filter_i.map(|f| f[j]).unwrap_or(1.0);
        // rho(w, w') = sum_j |F_j|^2 psi(w, j) psi*(w', j) w_j
        let rho = Mat::from_fn(ns, ns, |a, b| {
            (0..ni)
                .map(|j| {
                    self.amp[(a, j)] * self.amp[(b, j)].conj() * fi(j) * self.grid_i.weights[j]
                })
                .sum::<C64>()
        });
        // in the quadrature-weighted basis the density is W^1/2 rho W^1/2
        let ws = &self.grid_s.weights;
        let rw = Mat::from_fn(ns, ns, |a, b| rho[(a, b)] * (ws[a] * ws[b]).sqrt());
        let (w, v) = hermitian_eig(&rw);
        let mut parts = vec![];
        for (k, &p) in w.iter().enumerate() {
            if p > 1e-10 * w.iter().cloned().fold(0.0, f64::max) {
                let amp: Vec<C64> = (0..ns).map(|a| v[(a, k)] / ws[a].sqrt()).collect();
                parts.push((p, amp));
            }
        }
        Photon::mixed(mode, parts, &self.grid_s)
    }

    /// Fraction of heralds whose partner passes the signal filter (spectral
    /// part of the heralding efficiency; multiply by escape, transmission and
    /// detection efficiencies of the signal arm).
    pub fn filter_heralding(&self, filter_s: Option<&[f64]>, filter_i: Option<&[f64]>) -> f64 {
        let fs = |i: usize| filter_s.map(|f| f[i]).unwrap_or(1.0);
        let fi = |j: usize| filter_i.map(|f| f[j]).unwrap_or(1.0);
        let (mut num, mut den) = (0.0, 0.0);
        for i in 0..self.amp.nrows() {
            for j in 0..self.amp.ncols() {
                let p =
                    self.amp[(i, j)].norm_sqr() * self.grid_s.weights[i] * self.grid_i.weights[j];
                num += p * fs(i) * fi(j);
                den += p * fi(j);
            }
        }
        if den > 0.0 { num / den } else { 0.0 }
    }

    /// Gaussian model of the source: one two-mode squeezer per Schmidt mode
    /// with `sinh^2 r_k = mean_pairs * lambda_k^2` (the first-order JSA;
    /// time-ordering corrections are neglected). Modes `0..K` are signal,
    /// `K..2K` idler; `kmax` Schmidt modes are kept.
    pub fn gaussian_model(&self, kmax: usize) -> (Gaussian, Vec<f64>) {
        let s = self.schmidt();
        let k = kmax.min(s.lambdas.len()).max(1);
        let mut g = Gaussian::vacuum(2 * k);
        let mut rs = vec![];
        for (i, l) in s.lambdas.iter().take(k).enumerate() {
            let r = (self.mean_pairs * l * l).sqrt().asinh();
            rs.push(r);
            g.two_mode_squeeze(i, k + i, r, 0.0);
        }
        (g, rs)
    }
}

/// Statistics of a heralded single-photon source in the Gaussian model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Heralded {
    /// Probability per pulse that the herald detector clicks.
    pub p_herald: f64,
    /// Probability per pulse of a herald click and a signal click.
    pub p_coincidence: f64,
    /// Heralding efficiency `p_coincidence / p_herald`.
    pub heralding_efficiency: f64,
    /// Heralded second-order correlation of the signal, `<n(n-1)>/<n>^2`.
    pub g2_heralded: f64,
    /// Unheralded (marginal) `g2` of the signal arm, `1 + 1/K` ideally.
    pub g2_marginal: f64,
    /// Mean signal photon number given a herald.
    pub mean_signal_given_herald: f64,
}

/// Heralded-source statistics: the JSA's Gaussian model with total signal
/// and idler arm efficiencies `eta_s`, `eta_i` (escape, filtering, coupling,
/// detection), threshold detectors with dark-click probabilities `dark_s`,
/// `dark_i` per pulse.
pub fn heralded_statistics(
    jsa: &Jsa,
    kmax: usize,
    eta_s: f64,
    eta_i: f64,
    dark_s: f64,
    dark_i: f64,
) -> Heralded {
    let (mut g, _) = jsa.gaussian_model(kmax);
    let k = g.m / 2;
    for i in 0..k {
        g.loss(i, eta_s);
        g.loss(k + i, eta_i);
    }
    let sig: Vec<usize> = (0..k).collect();
    let idl: Vec<usize> = (k..2 * k).collect();
    let p0i = (1.0 - dark_i) * g.vacuum_probability(&idl);
    let p0s = (1.0 - dark_s) * g.vacuum_probability(&sig);
    let both: Vec<usize> = (0..2 * k).collect();
    let p00 = (1.0 - dark_s) * (1.0 - dark_i) * g.vacuum_probability(&both);
    let p_herald = 1.0 - p0i;
    let p_coinc = 1.0 - p0i - p0s + p00;
    // moments of the total signal number, unconditional and conditioned on idler vacuum
    let moments = |st: &Gaussian, modes: &[usize]| -> (f64, f64) {
        let nb = st.mean_photons();
        let cv = st.photon_covariance();
        let n1: f64 = modes.iter().map(|&i| nb[i]).sum();
        let mut n2 = 0.0;
        for &a in modes {
            for &b in modes {
                n2 += cv[(a, b)] + nb[a] * nb[b];
            }
        }
        (n1, n2 - n1)
    };
    let (m1, f2) = moments(&g, &sig);
    // project the idler modes on vacuum (heterodyne outcome 0, same conditional covariance)
    let mut cond = g.clone();
    for _ in 0..k {
        let last = cond.m - 1;
        cond = cond.heterodyne_condition(last, ZERO);
    }
    let pv = g.vacuum_probability(&idl);
    let (c1, c2) = moments(&cond, &sig);
    // a dark idler click heralds the unconditional state with probability dark_i
    let w_vac = pv * (1.0 - dark_i);
    let h1 = (m1 - w_vac * c1) / p_herald;
    let h2 = (f2 - w_vac * c2) / p_herald;
    Heralded {
        p_herald,
        p_coincidence: p_coinc,
        heralding_efficiency: if p_herald > 0.0 {
            p_coinc / p_herald
        } else {
            0.0
        },
        g2_heralded: if h1 > 0.0 { h2 / (h1 * h1) } else { 0.0 },
        g2_marginal: if m1 > 0.0 { f2 / (m1 * m1) } else { 0.0 },
        mean_signal_given_herald: h1,
    }
}

/// Spontaneous four-wave mixing in a microring: resonances, linewidths and
/// coupling as lightsim's ring simulations give them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RingSfwm {
    /// Pump, signal and idler resonance frequencies (Hz).
    pub f_pump: f64,
    pub f_signal: f64,
    pub f_idler: f64,
    /// Loaded quality factors.
    pub q_pump: f64,
    pub q_signal: f64,
    pub q_idler: f64,
    /// Escape efficiencies `Q_loaded / Q_external`.
    pub escape_pump: f64,
    pub escape_signal: f64,
    pub escape_idler: f64,
    /// Ring length (m), group index, waveguide nonlinear parameter (1/(W m)).
    pub length: f64,
    pub ng: f64,
    pub gamma: f64,
}

/// A Gaussian pump pulse: energy (J), intensity FWHM duration (s),
/// detuning of its carrier from the pump resonance (Hz).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pulse {
    pub energy: f64,
    pub duration: f64,
    #[serde(default)]
    pub detuning: f64,
}

impl Pulse {
    /// Full width at half maximum (Hz) of the power spectrum of the
    /// transform-limited pulse, `2 ln 2 / (pi duration)`.
    pub fn spectral_width(&self) -> f64 {
        2.0 * 2.0f64.ln() / (PI * self.duration)
    }
}

impl RingSfwm {
    fn kappa(f: f64, q: f64) -> f64 {
        PI * f / q
    }
    /// Nonlinear coupling `g = gamma hbar omega_p v_g^2 / L` (rad/s per photon^2).
    pub fn g(&self) -> f64 {
        let vg = crate::circuit::C0 / self.ng;
        self.gamma * HBAR * 2.0 * PI * self.f_pump * vg * vg / self.length
    }

    /// JSA for a pulse on `n x n` grids spanning `span` linewidths around the
    /// signal and idler resonances:
    ///
    /// `psi(ws, wi) = -i g sqrt(4 ke_s ke_i) H_s(ws) H_i(wi) A2(ws + wi)`,
    /// `H(w) = 1/(kappa - i (w - w0))`, `A2` the spectrum of `a_p(t)^2` with
    /// `a_p(w) = sqrt(2 ke_p) H_p(w) s_in(w)` the intracavity pump driven by
    /// the input photon flux amplitude `s_in`. The mean pair number is
    /// `int |psi|^2 dws dwi / (2 pi)^2`.
    pub fn jsa(&self, pulse: &Pulse, n: usize, span: f64) -> Result<Jsa> {
        if n < 3 {
            return Err(Error::Invalid("JSA grid needs at least 3 points".into()));
        }
        let (kp, ks, ki) = (
            Self::kappa(self.f_pump, self.q_pump),
            Self::kappa(self.f_signal, self.q_signal),
            Self::kappa(self.f_idler, self.q_idler),
        );
        let (kep, kes, kei) = (
            self.escape_pump * kp,
            self.escape_signal * ks,
            self.escape_idler * ki,
        );
        let g = self.g();
        // pump input in the frequency domain (offset from the pump resonance, rad/s)
        let n_ph = pulse.energy / (HBAR * 2.0 * PI * self.f_pump);
        let tau = pulse.duration / (2.0 * (2.0f64.ln()).sqrt()); // |s(t)|^2 ~ exp(-t^2 / tau^2)
        // s(t) = sqrt(n_ph / (sqrt(pi) tau)) exp(-t^2 / (2 tau^2)) e^{-i Delta t}
        // s(w) = int s(t) e^{i w t} dt = sqrt(n_ph / (sqrt(pi) tau)) sqrt(2 pi) tau exp(-(w - Delta)^2 tau^2 / 2)
        let delta = 2.0 * PI * pulse.detuning;
        let s_amp = (n_ph / (PI.sqrt() * tau)).sqrt() * (2.0 * PI).sqrt() * tau;
        let s_in = |w: f64| s_amp * (-(w - delta).powi(2) * tau * tau / 2.0).exp();
        let hp = |w: f64| C64::new(kp, -w).inv();
        let ap = |w: f64| hp(w) * s_in(w) * (2.0 * kep).sqrt();
        // pump grid wide enough for both the pulse and the resonance
        let wspan = 12.0 * (1.0 / tau).max(kp);
        // resolve both the pulse spectrum and the pump resonance
        let np = ((2.0 * wspan / ((1.0 / tau).min(kp) / 10.0)).ceil() as usize).clamp(801, 200_001);
        let dw = 2.0 * wspan / (np - 1) as f64;
        let wp: Vec<f64> = (0..np).map(|k| -wspan + k as f64 * dw + delta).collect();
        let apv: Vec<C64> = wp.iter().map(|&w| ap(w)).collect();
        // A2(Omega) = 1/(2 pi) int a_p(w') a_p(Omega - w') dw'  (Omega offset from 2 w_p0)
        let a2 = |om: f64| -> C64 {
            let mut s = ZERO;
            for (k, &w) in wp.iter().enumerate() {
                s += apv[k] * ap(om - w);
            }
            s * dw / (2.0 * PI)
        };
        let half_s = span * ks / (2.0 * PI);
        let half_i = span * ki / (2.0 * PI);
        let gs = Grid::uniform(self.f_signal, 2.0 * half_s, n);
        let gi = Grid::uniform(self.f_idler, 2.0 * half_i, n);
        let mismatch = 2.0 * PI * (self.f_signal + self.f_idler - 2.0 * self.f_pump);
        let mut amp = Mat::zeros(n, n);
        let pref = C64::new(0.0, -g * (4.0 * kes * kei).sqrt());
        // A2 depends on ws + wi only: tabulate on the sum grid
        let mut cache = std::collections::HashMap::new();
        for i in 0..n {
            let ws = 2.0 * PI * (gs.freqs[i] - self.f_signal);
            let hs = C64::new(ks, -ws).inv();
            for j in 0..n {
                let wi = 2.0 * PI * (gi.freqs[j] - self.f_idler);
                let hi = C64::new(ki, -wi).inv();
                let key = i + j; // uniform grids with equal spacing only if spans match
                let om = ws + wi + mismatch;
                let v = if (half_s - half_i).abs() < 1e-9 * half_s {
                    *cache.entry(key).or_insert_with(|| a2(om))
                } else {
                    a2(om)
                };
                amp[(i, j)] = pref * hs * hi * v;
            }
        }
        // mean pairs and normalisation (grids in Hz: dw = 2 pi df)
        let mut mu = 0.0;
        for i in 0..n {
            for j in 0..n {
                mu += amp[(i, j)].norm_sqr() * gs.weights[i] * gi.weights[j];
            }
        }
        // int dws dwi / (2 pi)^2 = int dfs dfi
        let norm = mu.sqrt();
        let amp = amp / C64::new(norm, 0.0);
        Ok(Jsa {
            grid_s: gs,
            grid_i: gi,
            amp,
            mean_pairs: mu,
        })
    }

    /// Mean pair number per pulse computed in the time domain, independently
    /// of [`RingSfwm::jsa`]: the intracavity pump `a_p(t)` is integrated from
    /// `da/dt = -k_p a + sqrt(2 ke_p) s_in(t)` and
    /// `mu = g^2 ke_s ke_i / (k_s k_i) int int a_p(t)^2 a_p*(t')^2 exp(-(k_s + k_i)|t - t'|) dt dt'`.
    pub fn pairs_time_domain(&self, pulse: &Pulse, nt: usize) -> f64 {
        let (kp, ks, ki) = (
            Self::kappa(self.f_pump, self.q_pump),
            Self::kappa(self.f_signal, self.q_signal),
            Self::kappa(self.f_idler, self.q_idler),
        );
        let (kep, kes, kei) = (
            self.escape_pump * kp,
            self.escape_signal * ks,
            self.escape_idler * ki,
        );
        let n_ph = pulse.energy / (HBAR * 2.0 * PI * self.f_pump);
        let tau = pulse.duration / (2.0 * (2.0f64.ln()).sqrt());
        let delta = 2.0 * PI * pulse.detuning;
        let t0 = -6.0 * tau - 2.0 / kp;
        let t1 = 6.0 * tau + 12.0 / kp;
        let dt = (t1 - t0) / nt as f64;
        let s = |t: f64| {
            C64::from_polar(
                (n_ph / (PI.sqrt() * tau)).sqrt() * (-t * t / (2.0 * tau * tau)).exp(),
                -delta * t,
            )
        };
        // exact exponential integrator for the linear ODE with s piecewise linear
        let mut a = ZERO;
        let mut a2 = Vec::with_capacity(nt);
        let e = (-kp * dt).exp();
        for k in 0..nt {
            let t = t0 + k as f64 * dt;
            let drive = (s(t) + s(t + dt)) * 0.5 * (2.0 * kep).sqrt();
            a = a * e + drive * ((1.0 - e) / kp);
            a2.push(a * a);
        }
        let g = self.g();
        let lam = ks + ki;
        // double integral with the exponential kernel by a forward/backward recursion
        let decay = (-lam * dt).exp();
        let mut acc = ZERO;
        let mut total = 0.0;
        for k in 0..nt {
            // sum_{l <= k} a2[l]* exp(-lam (k - l) dt)
            acc = acc * decay + a2[k].conj();
            // 2 Re(a2[k] * acc) counts l < k twice and l == k twice; correct the diagonal
            total += 2.0 * (a2[k] * acc).re - a2[k].norm_sqr();
        }
        g * g * kes * kei / (ks * ki) * total * dt * dt
    }

    /// Pair generation rate (pairs/s) for a continuous-wave pump of power
    /// `p` (W) on resonance, to first order: `g^2 |a_p|^4 4 ke_s ke_i /
    /// (2 k_s k_i (k_s + k_i))`, `|a_p|^2 = 2 ke_p P / (hbar w_p k_p^2)`.
    /// Equal to the low-gain output flux of the linearised Langevin
    /// equations, `G^2 / kappa` for equal linewidths and no intrinsic loss.
    pub fn cw_pair_rate(&self, p: f64) -> f64 {
        let (kp, ks, ki) = (
            Self::kappa(self.f_pump, self.q_pump),
            Self::kappa(self.f_signal, self.q_signal),
            Self::kappa(self.f_idler, self.q_idler),
        );
        let (kep, kes, kei) = (
            self.escape_pump * kp,
            self.escape_signal * ks,
            self.escape_idler * ki,
        );
        let np = 2.0 * kep * p / (HBAR * 2.0 * PI * self.f_pump * kp * kp);
        let g = self.g();
        g * g * np * np * 4.0 * kes * kei / (2.0 * ks * ki * (ks + ki))
    }
}

/// Spontaneous parametric down-conversion in a quasi-phase-matched
/// waveguide, from its guided modes as a mode solver gives them (effective
/// and group indices at the three centre frequencies, the effective area of
/// their overlap in the nonlinear material) and the nonlinear coefficient.
/// The pump is at `f_signal + f_idler`.
///
/// To first order in the dispersion the phase mismatch of a signal at
/// `f_s` and a pump at `f_p` (the idler at `f_p - f_s`) is
///
/// `dbeta = dbeta_0 + (2 pi / c) [(ng_p - ng_i) (f_p - f_p0) - (ng_s - ng_i) (f_s - f_s0)]`,
///
/// with `dbeta_0 = (2 pi / c) (n_p f_p0 - n_s f_s0 - n_i f_i0) - 2 pi / period`.
/// In the low-gain regime a pump of power `P` gives, per unit of signal
/// frequency, `G L^2 sinc^2(dbeta L / 2)` pairs per second with
/// `G = 2 d_eff^2 w_s w_i P / (eps0 c^3 n_p n_s n_i A)` (the square of the
/// parametric gain per length; `w = 2 pi f`): the rate of Fiorentino et al.,
/// Opt. Express 15, 7479 (2007), for a waveguide.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WaveguideSpdc {
    /// Signal and idler centre frequencies (Hz).
    pub f_signal: f64,
    pub f_idler: f64,
    /// Effective indices of the pump, signal and idler modes.
    pub n_pump: f64,
    pub n_signal: f64,
    pub n_idler: f64,
    /// Group indices of the three modes.
    pub ng_pump: f64,
    pub ng_signal: f64,
    pub ng_idler: f64,
    /// Length of the poled waveguide (m).
    pub length: f64,
    /// Effective nonlinear coefficient (m/V): `2 d33 / pi` for first-order
    /// quasi-phase matching with half of each period inverted.
    pub d_eff: f64,
    /// Effective area of the overlap of the three modes (m^2),
    /// `prod_j int |E_j|^2 dA / |int E_p E_s* E_i* dA|^2` with the last
    /// integral over the nonlinear material.
    pub area: f64,
    /// Poling period (m); without it, the period that phase-matches the
    /// centre frequencies ([`WaveguideSpdc::qpm_period`]).
    #[serde(default)]
    pub period: Option<f64>,
}

impl WaveguideSpdc {
    /// Pump frequency (Hz).
    pub fn f_pump(&self) -> f64 {
        self.f_signal + self.f_idler
    }

    /// The first-order poling period (m) that phase-matches the centre
    /// frequencies: `1 / (n_p / lambda_p - n_s / lambda_s - n_i / lambda_i)`.
    pub fn qpm_period(&self) -> f64 {
        crate::circuit::C0
            / (self.n_pump * self.f_pump()
                - self.n_signal * self.f_signal
                - self.n_idler * self.f_idler)
    }

    /// Phase mismatch (rad/m) of a signal at `f_s` with a pump at `f_p`
    /// (Hz), with the poling period of the waveguide.
    pub fn mismatch(&self, f_s: f64, f_p: f64) -> f64 {
        let c = crate::circuit::C0;
        let centre = 2.0 * PI / self.qpm_period()
            - 2.0 * PI / self.period.unwrap_or_else(|| self.qpm_period());
        centre
            + 2.0 * PI / c
                * ((self.ng_pump - self.ng_idler) * (f_p - self.f_pump())
                    - (self.ng_signal - self.ng_idler) * (f_s - self.f_signal))
    }

    /// Full width at half maximum (Hz) of the pair spectrum of a
    /// monochromatic pump, `0.886 c / (L |ng_s - ng_i|)`.
    pub fn bandwidth(&self) -> f64 {
        SINC2_FWHM * crate::circuit::C0 / (self.length * (self.ng_signal - self.ng_idler).abs())
    }

    /// Temporal walk-off (s) of the pump from the slower-matched of the two
    /// photons over the length, `(L / c) max(|ng_p - ng_s|, |ng_p - ng_i|)`:
    /// a pump pulse much longer than this acts as a continuous wave.
    pub fn walk_off(&self) -> f64 {
        self.length / crate::circuit::C0
            * (self.ng_pump - self.ng_signal)
                .abs()
                .max((self.ng_pump - self.ng_idler).abs())
    }

    /// `G / P` (1/(W m^2)): the square of the parametric gain per length for
    /// one watt of pump.
    pub fn gain_per_watt(&self) -> f64 {
        let c = crate::circuit::C0;
        let (ws, wi) = (2.0 * PI * self.f_signal, 2.0 * PI * self.f_idler);
        2.0 * self.d_eff * self.d_eff * ws * wi
            / (EPS0 * c * c * c * self.n_pump * self.n_signal * self.n_idler * self.area)
    }

    /// Pairs per second and per hertz of signal frequency at `f_s`, for a
    /// monochromatic pump of power `p` (W) at the pump centre frequency.
    pub fn spectral_rate(&self, p: f64, f_s: f64) -> f64 {
        let x = 0.5 * self.mismatch(f_s, self.f_pump()) * self.length;
        let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
        self.gain_per_watt() * p * self.length * self.length * sinc * sinc
    }

    /// Pair generation rate (pairs/s) for a continuous-wave pump of power
    /// `p` (W): the integral of [`WaveguideSpdc::spectral_rate`] over the
    /// signal frequency, `G L c / |ng_s - ng_i|`.
    pub fn cw_pair_rate(&self, p: f64) -> f64 {
        self.gain_per_watt() * p * self.length * crate::circuit::C0
            / (self.ng_signal - self.ng_idler).abs()
    }

    /// JSA of a Gaussian pump pulse (energy, intensity FWHM duration; its
    /// detuning shifts the pump from `f_signal + f_idler`) on `n x n` grids
    /// of widths `span_s`, `span_i` (Hz) around the centre frequencies:
    ///
    /// `psi(f_s, f_i) = sqrt(G / P) L a(f_s + f_i) sinc(dbeta L / 2) exp(i dbeta L / 2)`,
    ///
    /// with `|a(f)|^2` the energy spectrum of the pulse (J/Hz). The mean pair
    /// number per pulse, `int |psi|^2 df_s df_i`, is absolute; for a pulse
    /// much longer than the walk-off it is the continuous-wave rate per watt
    /// times the pulse energy, when the grids hold the whole spectrum (its
    /// tails fall as the inverse square of the distance from the centre).
    /// The grids must resolve the pump spectrum, which is much narrower than
    /// the pairs': a spacing above half its width
    /// ([`Pulse::spectral_width`]) is refused.
    pub fn jsa(&self, pulse: &Pulse, n: usize, span_s: f64, span_i: f64) -> Result<Jsa> {
        if n < 3 {
            return Err(Error::Invalid("JSA grid needs at least 3 points".into()));
        }
        let step = span_s.max(span_i) / (n - 1) as f64;
        if step > 0.5 * pulse.spectral_width() {
            let need = (span_s.max(span_i) / (0.5 * pulse.spectral_width())).ceil() as usize + 1;
            return Err(Error::Invalid(format!(
                "the JSA grids do not resolve the pump spectrum ({:.3e} Hz wide, grid step {step:.3e} Hz): {need} points or more are needed for these spans",
                pulse.spectral_width()
            )));
        }
        let gs = Grid::uniform(self.f_signal, span_s, n);
        let gi = Grid::uniform(self.f_idler, span_i, n);
        // field envelope exp(-t^2 / (2 tau^2)): energy spectrum E 2 sqrt(pi) tau exp(-(2 pi tau)^2 (f - f_p)^2)
        let tau = pulse.duration / (2.0 * (2.0f64.ln()).sqrt());
        let fp = self.f_pump() + pulse.detuning;
        let pump = |f: f64| {
            (pulse.energy * 2.0 * PI.sqrt() * tau).sqrt()
                * (-0.5 * (2.0 * PI * tau * (f - fp)).powi(2)).exp()
        };
        let pref = self.gain_per_watt().sqrt() * self.length;
        let mut amp = Mat::zeros(n, n);
        let mut mu = 0.0;
        for i in 0..n {
            for j in 0..n {
                let f = gs.freqs[i] + gi.freqs[j];
                let x = 0.5 * self.mismatch(gs.freqs[i], f) * self.length;
                let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
                amp[(i, j)] = C64::from_polar(pref * pump(f) * sinc, x);
                mu += amp[(i, j)].norm_sqr() * gs.weights[i] * gi.weights[j];
            }
        }
        if mu.is_nan() || mu <= 0.0 {
            return Err(Error::Invalid(
                "the JSA grids hold none of the pair spectrum".into(),
            ));
        }
        Ok(Jsa {
            grid_s: gs,
            grid_i: gi,
            amp: amp / C64::new(mu.sqrt(), 0.0),
            mean_pairs: mu,
        })
    }
}

/// Type-0/I/II SPDC in a waveguide of length `length`: JSA shape
/// `alpha(ws + wi) sinc(dk L / 2) exp(i dk L / 2)` with a Gaussian pump of
/// rms spectral width `sigma_p` (Hz, intensity) centred at `f_s0 + f_i0`, and
/// `dk = (ws - ws0)(1/v_p - 1/v_s) + (wi - wi0)(1/v_p - 1/v_i)` (perfect
/// phase matching at the centre, first-order dispersion from group indices).
/// The pair number per pulse is given (it scales with the pump energy and
/// chi(2) overlap, not computed here).
pub fn spdc_waveguide(
    f_s0: f64,
    f_i0: f64,
    ng_p: f64,
    ng_s: f64,
    ng_i: f64,
    length: f64,
    sigma_p: f64,
    mean_pairs: f64,
    n: usize,
    span_s: f64,
    span_i: f64,
) -> Jsa {
    let gs = Grid::uniform(f_s0, span_s, n);
    let gi = Grid::uniform(f_i0, span_i, n);
    let c = crate::circuit::C0;
    let mut amp = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let (dfs, dfi) = (gs.freqs[i] - f_s0, gi.freqs[j] - f_i0);
            let dk = 2.0 * PI * (dfs * (ng_p - ng_s) + dfi * (ng_p - ng_i)) / c;
            let x = dk * length / 2.0;
            let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
            let pump = (-((dfs + dfi) / (2.0 * sigma_p)).powi(2)).exp();
            amp[(i, j)] = C64::from_polar(pump * sinc, x);
        }
    }
    let mut nrm = 0.0;
    for i in 0..n {
        for j in 0..n {
            nrm += amp[(i, j)].norm_sqr() * gs.weights[i] * gi.weights[j];
        }
    }
    Jsa {
        grid_s: gs,
        grid_i: gi,
        amp: amp / C64::new(nrm.sqrt(), 0.0),
        mean_pairs,
    }
}

/// A quantum-dot-like emitter: radiative lifetime `t1` (s), pure dephasing
/// rate `gamma_star` (1/s, coherence decays as `exp(-(1/2T1 + gamma*) |t - t'|)`),
/// centre frequency, single-photon probability `p1` and two-photon
/// probability `p2` per excitation pulse.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Emitter {
    pub f0: f64,
    pub t1: f64,
    #[serde(default)]
    pub gamma_star: f64,
    #[serde(default = "one")]
    pub p1: f64,
    #[serde(default)]
    pub p2: f64,
}

fn one() -> f64 {
    1.0
}

impl Emitter {
    /// `T2 = 1 / (1/(2 T1) + gamma*)`.
    pub fn t2(&self) -> f64 {
        1.0 / (0.5 / self.t1 + self.gamma_star)
    }
    /// Indistinguishability of two photons, `T2 / (2 T1)` (Bylander et al.,
    /// EPJ D 22, 295 (2003)).
    pub fn indistinguishability(&self) -> f64 {
        self.t2() / (2.0 * self.t1)
    }
    /// `g2(0) = 2 p2 / (p1 + 2 p2)^2` of the emitted light.
    pub fn g2(&self) -> f64 {
        let n = self.p1 + 2.0 * self.p2;
        if n > 0.0 {
            2.0 * self.p2 / (n * n)
        } else {
            0.0
        }
    }
    /// Spectral density matrix of one emitted photon on `grid`, from the
    /// temporal density `rho(t, t') = G exp(-G (t + t')/2) exp(-gamma* |t - t'|)`
    /// (`G = 1/T1`, `t, t' > 0`) Fourier transformed on a time grid; returned
    /// as a mixture of pure packets entering `mode`.
    pub fn photon(&self, mode: usize, grid: &Grid, nt: usize) -> Photon {
        let gam = 1.0 / self.t1;
        let tmax = 12.0 * self.t1;
        let dt = tmax / nt as f64;
        let ts: Vec<f64> = (0..nt).map(|k| (k as f64 + 0.5) * dt).collect();
        let nf = grid.len();
        // F[f, t] = e^{i 2 pi (f - f0) t} dt
        let fm = Mat::from_fn(nf, nt, |a, k| {
            C64::from_polar(dt, 2.0 * PI * (grid.freqs[a] - self.f0) * ts[k])
        });
        let rt = Mat::from_fn(nt, nt, |k, l| {
            C64::new(
                gam * (-gam * (ts[k] + ts[l]) / 2.0).exp()
                    * (-self.gamma_star * (ts[k] - ts[l]).abs()).exp(),
                0.0,
            )
        });
        let rf = &fm * rt * fm.adjoint(); // rho(f, f') up to 1/(2 pi) density factors
        let ws = &grid.weights;
        let rw = Mat::from_fn(nf, nf, |a, b| rf[(a, b)] * (ws[a] * ws[b]).sqrt());
        let (w, v) = hermitian_eig(&rw);
        let wmax = w.iter().cloned().fold(0.0, f64::max);
        let parts = w
            .iter()
            .enumerate()
            .filter(|(_, p)| **p > 1e-8 * wmax)
            .map(|(k, &p)| {
                (
                    p,
                    (0..nf)
                        .map(|a| v[(a, k)] / ws[a].sqrt())
                        .collect::<Vec<C64>>(),
                )
            })
            .collect();
        Photon::mixed(mode, parts, grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring() -> RingSfwm {
        let fsr = 200e9;
        let f0 = 1.934e14;
        RingSfwm {
            f_pump: f0,
            f_signal: f0 + fsr,
            f_idler: f0 - fsr,
            q_pump: 2e5,
            q_signal: 2e5,
            q_idler: 2e5,
            escape_pump: 1.0,
            escape_signal: 1.0,
            escape_idler: 1.0,
            length: 2.2e-4,
            ng: 1.9,
            gamma: 1.0,
        }
    }

    #[test]
    fn jsa_pairs_match_time_domain() {
        // frequency-domain JSA vs an independent time-domain integral, for pulses
        // shorter than, comparable to and longer than the cavity lifetime
        let r = ring();
        for duration in [0.1e-9, 0.4e-9, 1.5e-9] {
            let pulse = Pulse {
                energy: 1e-12,
                duration,
                detuning: 0.0,
            };
            let jsa = r.jsa(&pulse, 161, 16.0).unwrap();
            let td = r.pairs_time_domain(&pulse, 40000);
            let rel = (jsa.mean_pairs - td).abs() / td;
            assert!(
                rel < 0.01,
                "duration {duration}: JSA {} vs time domain {} (rel {rel})",
                jsa.mean_pairs,
                td
            );
        }
        // and the long-pulse limit approaches the CW rate times the duration
        let duration = 8e-9;
        let pulse = Pulse {
            energy: 1e-12,
            duration,
            detuning: 0.0,
        };
        let tau = duration / (2.0 * (2.0f64.ln()).sqrt());
        let p_peak = 1e-12 / (PI.sqrt() * tau);
        let cw = r.cw_pair_rate(p_peak) * tau * (PI / 2.0).sqrt();
        let td = r.pairs_time_domain(&pulse, 40000);
        assert!((td - cw).abs() / cw < 0.02, "td {td} vs cw {cw}");
    }

    /// The waveguide of S. Oh et al., arXiv:2611.37921 (thin-film lithium
    /// niobate, 523.5 nm -> 790 nm + 1550 nm), with the indices of the paper.
    fn tfln() -> WaveguideSpdc {
        let c = crate::circuit::C0;
        WaveguideSpdc {
            f_signal: c / 790e-9,
            f_idler: c / 1550e-9,
            n_pump: 1.977,
            n_signal: 1.782,
            n_idler: 1.543,
            ng_pump: 2.511,
            ng_signal: 2.217,
            ng_idler: 1.806,
            length: 3e-3,
            d_eff: 2.0 * 27e-12 / PI,
            area: 1.02e-12,
            period: None,
        }
    }

    #[test]
    fn waveguide_spdc_reproduces_a_published_design() {
        let w = tfln();
        // the numbers of the paper: period 1.9 um, bandwidth 216 GHz, walk-off 7.0 ps, about 100 MHz at 35 uW
        assert!(
            (w.qpm_period() - 1.9e-6).abs() < 0.01e-6,
            "period {}",
            w.qpm_period()
        );
        assert!(
            (w.bandwidth() - 216e9).abs() < 1.5e9,
            "bandwidth {}",
            w.bandwidth()
        );
        assert!(
            (w.walk_off() - 7.0e-12).abs() < 0.1e-12,
            "walk-off {}",
            w.walk_off()
        );
        let rate = w.cw_pair_rate(35e-6);
        assert!((rate - 100e6).abs() < 2e6, "rate {rate}");
        // the closed form is the integral of the spectrum (its tails fall as 1/f^2: 2000 half-widths leave 1e-3)
        let half = w.bandwidth();
        let (n, span) = (400_001, 4000.0 * half);
        let df = span / (n - 1) as f64;
        let sum: f64 = (0..n)
            .map(|k| w.spectral_rate(35e-6, w.f_signal - span / 2.0 + k as f64 * df))
            .sum::<f64>()
            * df;
        assert!(
            (sum - rate).abs() / rate < 2e-3,
            "integral {sum} vs closed form {rate}"
        );
        // half of the peak at half the width from the centre
        let peak = w.spectral_rate(1.0, w.f_signal);
        assert!((w.spectral_rate(1.0, w.f_signal + 0.5 * half) / peak - 0.5).abs() < 1e-9);
        // a period that is off moves the spectrum and leaves the rate
        let off = WaveguideSpdc {
            period: Some(1.0005 * w.qpm_period()),
            ..w.clone()
        };
        assert!(off.spectral_rate(1.0, off.f_signal) < 0.9 * peak);
        assert_eq!(off.cw_pair_rate(1.0), w.cw_pair_rate(1.0));
    }

    #[test]
    fn waveguide_spdc_pairs_per_pulse() {
        // a pulse seven times longer than the walk-off: the pair number is the continuous-wave rate per watt times the energy
        let w = tfln();
        let pulse = Pulse {
            energy: 35e-15,
            duration: 50e-12,
            detuning: 0.0,
        };
        // grids along the phase-matching curve: the pump is 9 GHz wide, the pairs 216 GHz
        let jsa = w.jsa(&pulse, 1601, 4.0e12, 4.0e12).unwrap();
        let cw = w.cw_pair_rate(1.0) * pulse.energy;
        // (the grids hold the spectrum out to about eight of its zeros on each side: 98.7 % of the pairs)
        assert!(
            jsa.mean_pairs < cw && jsa.mean_pairs > 0.98 * cw,
            "pairs {} vs {cw}",
            jsa.mean_pairs
        );
        // 35 fJ per pulse at 1 GHz is 35 uW: a tenth of a pair per pulse
        assert!((cw - 0.1).abs() < 0.002, "{cw}");
        // many spectral modes: the pump is much narrower than the phase matching
        let s = jsa.schmidt();
        assert!(s.k > 10.0, "Schmidt number {}", s.k);
        // twice the energy, twice the pairs
        let twice = w
            .jsa(
                &Pulse {
                    energy: 70e-15,
                    ..pulse.clone()
                },
                1601,
                4.0e12,
                4.0e12,
            )
            .unwrap();
        assert!((twice.mean_pairs / jsa.mean_pairs - 2.0).abs() < 1e-9);
        // grids too coarse for the pump (8.8 GHz wide) are refused, with the number of points that would do
        assert!((pulse.spectral_width() - 8.83e9).abs() < 0.01e9);
        let e = w
            .jsa(&pulse, 401, 4.0e12, 4.0e12)
            .err()
            .expect("a coarse grid")
            .to_string();
        assert!(
            e.contains("do not resolve the pump") && e.contains("908 points"),
            "{e}"
        );
    }

    #[test]
    fn emitter_indistinguishability() {
        let e = Emitter {
            f0: 3.3e14,
            t1: 100e-12,
            gamma_star: 2e9,
            p1: 1.0,
            p2: 0.0,
        };
        let fw = 1.0 / (2.0 * PI * e.t2());
        let grid = Grid::uniform(e.f0, 400.0 * fw, 801);
        let ph = e.photon(0, &grid, 600);
        let pur = ph.purity(&grid);
        assert!(
            (pur - e.indistinguishability()).abs() < 0.02,
            "{pur} vs {}",
            e.indistinguishability()
        );
    }
}
