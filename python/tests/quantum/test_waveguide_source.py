"""The SPDC waveguide source: from three guided modes to pair rates."""

import pytest

import lightsim.quantum as lq
from lightsim.quantum.lightsim_bridge import waveguide_spdc

C0 = 299792458.0

# the modes of S. Oh et al., arXiv:2611.37921 (thin-film lithium niobate, 523.5 nm -> 790 nm + 1550 nm)
SIGNAL = {"freq_hz": C0 / 790e-9, "neff": 1.782, "ng": 2.217}
IDLER = {"freq_hz": C0 / 1550e-9, "neff": 1.543, "ng": 1.806}
PUMP = {"freq_hz": SIGNAL["freq_hz"] + IDLER["freq_hz"], "neff": 1.977, "ng": 2.511}


def test_waveguide_source_reproduces_a_published_design():
    wg = waveguide_spdc(PUMP, SIGNAL, IDLER, length=3e-3, d_eff=17.2e-12, area=1.02e-12)
    r = lq.run({"tasks": [{"type": "waveguide_source", "waveguide": wg, "power": 35e-6, "pulse": {"energy": 35e-15, "duration": 50e-12}}]})["results"][0]
    # the paper: period 1.9 um, bandwidth 216 GHz, walk-off 7.0 ps, about 100 MHz at 35 uW
    assert abs(r["poling_period"] - 1.9e-6) < 0.01e-6
    assert abs(r["bandwidth"] - 216e9) < 1.5e9
    assert abs(r["walk_off"] - 7.0e-12) < 0.1e-12
    assert abs(r["pair_rate"] - 100e6) < 2e6
    assert abs(r["mean_pairs_quasi_cw"] - 0.1) < 0.002 and 0.98 * r["mean_pairs_quasi_cw"] < r["mean_pairs"] < r["mean_pairs_quasi_cw"]
    # grids that do not resolve the pump are refused
    with pytest.raises(Exception, match="do not resolve the pump"):
        lq.run({"tasks": [{"type": "waveguide_source", "waveguide": wg, "pulse": {"energy": 35e-15, "duration": 50e-12}, "points": 201}]})
    # twice the area, half the rate; a period of one's own is kept
    half = lq.run({"tasks": [{"type": "waveguide_source", "waveguide": {**wg, "area": 2.04e-12, "period": 1.91e-6}, "power": 35e-6}]})["results"][0]
    assert abs(half["pair_rate"] / r["pair_rate"] - 0.5) < 1e-12 and half["poling_period"] == 1.91e-6 and half["qpm_period"] == r["qpm_period"]


def test_waveguide_spdc_checks_its_modes():
    with pytest.raises(ValueError, match="sum of signal and idler"):
        waveguide_spdc({**PUMP, "freq_hz": 1.02 * PUMP["freq_hz"]}, SIGNAL, IDLER, length=3e-3, d_eff=17.2e-12, area=1e-12)
    with pytest.raises(ValueError, match="overlap area"):
        waveguide_spdc(PUMP, SIGNAL, IDLER, length=3e-3, d_eff=17.2e-12)
