# Sources and detectors

## Microring SFWM sources

`RingSfwm` (JSON task `ring_source`) takes the pump, signal and idler
resonance frequencies, loaded quality factors and escape efficiencies (what
lightsim's harmonic inversion and through-port spectra give), the ring
length, group index and the waveguide nonlinear parameter gamma. For a
Gaussian pump pulse (energy, duration, detuning) it computes the joint
spectral amplitude

`psi(ws, wi) = -i g sqrt(4 ke_s ke_i) H_s(ws) H_i(wi) A2(ws + wi)`,

with `H(w) = 1 / (kappa - i (w - w0))`, `g = gamma hbar omega_p v_g^2 / L`
and `A2` the spectrum of the squared intracavity pump. The mean pair number
per pulse is absolute (`int |psi|^2 dws dwi / (2 pi)^2`); it is checked
against an independent time-domain integral and, for long pulses, against the
low-gain output flux of the linearised Langevin equations (CW pair rate).

From the JSA: Schmidt decomposition (purity, Schmidt number), the heralded
signal photon (a mixed spectral state, with an idler filter) for interference
in the spectral engine, the spectral heralding efficiency with filters, and a
Gaussian model (one two-mode squeezer per Schmidt mode, `sinh^2 r_k = mu
lambda_k^2`) for multi-pair statistics: herald and coincidence probabilities,
heralding efficiency, heralded and marginal g2, with arm efficiencies and
dark counts.

## SPDC in a waveguide

`WaveguideSpdc` (JSON task `waveguide_source`) takes what a mode solver gives
for a quasi-phase-matched waveguide: the effective and group indices of the
pump, signal and idler modes, the effective area of their overlap in the
nonlinear material (`lightsim.fem.overlap_area`), the nonlinear coefficient
(`2 d33 / pi` for first-order quasi-phase matching) and the poled length.
With first-order dispersion the mismatch of a signal at `f_s` and a pump at
`f_p` is

`dbeta = dbeta_0 + (2 pi / c) [(ng_p - ng_i) (f_p - f_p0) - (ng_s - ng_i) (f_s - f_s0)]`,

and a pump of power `P` gives `G L^2 sinc^2(dbeta L / 2)` pairs per second
and per hertz of signal frequency, `G = 2 d_eff^2 w_s w_i P / (eps0 c^3 n_p
n_s n_i A)`. From these: the poling period that phase-matches the centre
frequencies, `1 / (n_p / lambda_p - n_s / lambda_s - n_i / lambda_i)`; the
bandwidth of the pairs, `0.886 c / (L |ng_s - ng_i|)`; the walk-off of the
pump, `(L / c) max(|ng_p - ng_s|, |ng_p - ng_i|)`; the pair rate of a
continuous-wave pump, `G L c / |ng_s - ng_i|`; and for a pump pulse the JSA
`sqrt(G / P) L a(f_s + f_i) sinc(dbeta L / 2) exp(i dbeta L / 2)` with its
absolute pair number per pulse, which for a pulse much longer than the
walk-off is the continuous-wave rate per watt times the pulse energy. The
grids of the JSA must resolve the pump spectrum, which is far narrower than
the pairs' (a grid that does not is refused, with the number of points that
would).

The waveguide of S. Oh et al., arXiv:2611.37921 (thin-film lithium niobate,
523.5 nm into 790 nm and 1550 nm, 3 mm, with the indices and the area of
the paper), pumped with 50 ps pulses at 1 GHz and 35 uW:

```python
from lightsim.quantum import run
from lightsim.quantum.lightsim_bridge import waveguide_spdc

c = 299792458.0
signal = {"freq_hz": c / 790e-9, "neff": 1.782, "ng": 2.217}
idler = {"freq_hz": c / 1550e-9, "neff": 1.543, "ng": 1.806}
pump = {"freq_hz": signal["freq_hz"] + idler["freq_hz"], "neff": 1.977, "ng": 2.511}
source = waveguide_spdc(pump, signal, idler, length=3e-3, d_eff=17.2e-12, area=1.02e-12)
r = run({"tasks": [{"type": "waveguide_source", "waveguide": source, "power": 35e-6,
                    "pulse": {"energy": 35e-15, "duration": 50e-12}, "eta_signal": 0.126, "eta_idler": 0.0136}]})["results"][0]
print(f"period {r['poling_period'] * 1e6:.3f} um, bandwidth {r['bandwidth'] / 1e9:.0f} GHz, walk-off {r['walk_off'] * 1e12:.2f} ps")
print(f"{r['pair_rate'] / 1e6:.1f} MHz at 35 uW; {r['mean_pairs']:.4f} pairs per pulse, Schmidt number {r['schmidt_number']:.1f}")
h = r["heralded"]
print(f"heralds per pulse {h['p_herald']:.2e}, heralding efficiency {h['heralding_efficiency']:.3f}, "
      f"heralded g2 {h['g2_heralded']:.3f} ({r['schmidt_modes']} modes, {r['schmidt_weight']:.2f} of the pairs)")
```

```text
period 1.898 um, bandwidth 215 GHz, walk-off 7.05 ps
99.3 MHz at 35 uW; 0.0980 pairs per pulse, Schmidt number 26.8
heralds per pulse 1.27e-03, heralding efficiency 0.137, heralded g2 0.168 (71 modes, 0.95 of the pairs)
```

The paper gives 1.9 um, 216 GHz, 7.0 ps and about 100 MHz. The pairs of a
waveguide spread over many Schmidt modes with a long tail, since the phase
matching is a sinc: the heralding statistics keep the modes that hold 95 %
of the pairs (120 at most, `schmidt_modes` sets the number) and report the
share. The efficiencies here are the on-chip losses the paper estimates for
the two photons (9.00 dB and 18.67 dB).

`spdc_waveguide` gives the JSA shape alone, from the pump bandwidth and the
group indices, with the pair number per pulse as an input.

## Single-photon emitters

`Emitter` (lifetime T1, pure dephasing rate, one- and two-photon
probabilities): the photon's spectral density matrix is the Fourier transform
of `rho(t, t') = G exp(-G (t + t')/2) exp(-gamma* |t - t'|)`, so two photons
interfere with visibility `T2 / 2 T1`; `g2 = 2 p2 / (p1 + 2 p2)^2`.

## Detectors

A detector is `P(k | n)`: efficiency (binomial thinning), Poisson dark counts
per gate, photon-number resolution (full, capped, threshold, or `bins`
threshold detectors behind a splitter reporting the number of clicks). It
acts as a POVM in Fock measurements and gates. `measured_rate(r, tau)` gives
the dead-time-limited count rate; `window_efficiency(window, sigma)` the
fraction of events inside a coincidence window for Gaussian timing jitter.
