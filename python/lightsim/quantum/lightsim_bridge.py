"""Connections to lightsim (optional dependency).

lightsim.quantum never imports lightsim at module import time; these helpers
import it when called. They turn lightsim results into lightsim.quantum
components:

* :func:`sparams_component` runs ``lightsim.sparams.write_sparameters`` on a
  gdsfactory component and returns a table component with chosen forward
  input and output ports;
* :func:`ring_component` builds an all-pass ring from harmonic-inversion
  resonances (``lightsim.resonance.harminv``) and an escape efficiency;
* :func:`ring_sfwm` builds the SFWM source description of a ring from three
  resonances (idler, pump, signal);
* :func:`waveguide_spdc` builds the SPDC source description of a
  quasi-phase-matched waveguide from its three guided modes.
"""

from __future__ import annotations

from .circuit import ring_from_resonance, table_from_sparams


def sparams_component(component, inputs, outputs, wavelengths=None, **kwargs) -> dict:
    """S-matrix of a gdsfactory component computed with lightsim (3-D FDTD),
    as a lightsim.quantum table component."""
    from lightsim.sparams import write_sparameters  # noqa: PLC0415

    sp = write_sparameters(component, wavelengths=wavelengths, **kwargs)
    return table_from_sparams(sp, inputs=inputs, outputs=outputs)


def ring_component(resonance, fsr: float, escape: float) -> dict:
    """All-pass ring from one ``lightsim.resonance.Resonance`` (frequency and
    loaded Q), the free spectral range (Hz) and the escape efficiency."""
    return ring_from_resonance(resonance.freq, resonance.Q, fsr, escape=escape)


def ring_sfwm(idler, pump, signal, escapes, length: float, ng: float, gamma: float) -> dict:
    """SFWM ring description (``ring_source`` task) from three resonances
    (objects with ``freq`` and ``Q``, or dicts with ``freq_hz`` and ``Q``),
    escape efficiencies ``(idler, pump, signal)``, ring length (m), group
    index and waveguide nonlinear parameter (1/(W m))."""

    def f(r):
        return r["freq_hz"] if isinstance(r, dict) else r.freq

    def q(r):
        return r["Q"] if isinstance(r, dict) else r.Q

    ei, ep, es = escapes
    return {
        "f_pump": f(pump), "f_signal": f(signal), "f_idler": f(idler),
        "q_pump": q(pump), "q_signal": q(signal), "q_idler": q(idler),
        "escape_pump": ep, "escape_signal": es, "escape_idler": ei,
        "length": length, "ng": ng, "gamma": gamma,
    }


def waveguide_spdc(pump, signal, idler, length: float, d_eff: float, area: float | None = None, region=None, period: float | None = None) -> dict:
    """SPDC waveguide description (``waveguide_source`` task) from the three
    guided modes: objects with ``freq``, ``neff`` and ``n_group`` (the modes
    of ``lightsim.fem.solve_modes``, whose group index holds the dispersion
    of the materials, or of ``CrossSection.solve(..., group_index=True)``),
    or dicts with ``freq_hz``, ``neff`` and ``ng``.

    ``length``: poled length (m); ``d_eff``: effective nonlinear coefficient
    (m/V; ``2 d33 / pi`` for first-order quasi-phase matching); ``area``:
    effective area of the overlap of the three modes (m^2), or ``region``,
    the nonlinear region(s) of the mesh, from which
    ``lightsim.fem.overlap_area`` computes it for finite-element modes of
    one mesh; ``period``: poling period (m), by default the one that
    phase-matches the three modes.
    """

    def get(m, key, attr):
        if isinstance(m, dict):
            return float(m[key])
        v = getattr(m, attr)
        if v is None:
            raise ValueError(f"the mode at {m.freq:.4g} Hz has no {attr}: solve it with the group index")
        return float(v.real if hasattr(v, "real") else v)

    if area is None:
        if region is None:
            raise ValueError("give the overlap area of the three modes, or the nonlinear region to compute it from")
        from lightsim.fem import overlap_area  # noqa: PLC0415

        area = overlap_area(pump, signal, idler, region)
    fs, fi, fp = (get(m, "freq_hz", "freq") for m in (signal, idler, pump))
    if abs(fs + fi - fp) > 2e-3 * fp:
        raise ValueError(f"the pump is not at the sum of signal and idler: {fp:.6g} Hz against {fs + fi:.6g} Hz")
    out = {
        "f_signal": fs, "f_idler": fi,
        "n_pump": get(pump, "neff", "neff"), "n_signal": get(signal, "neff", "neff"), "n_idler": get(idler, "neff", "neff"),
        "ng_pump": get(pump, "ng", "n_group"), "ng_signal": get(signal, "ng", "n_group"), "ng_idler": get(idler, "ng", "n_group"),
        "length": float(length), "d_eff": float(d_eff), "area": float(area),
    }
    if period is not None:
        out["period"] = float(period)
    return out
