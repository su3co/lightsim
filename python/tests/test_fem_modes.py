"""lightsim.fem full-vectorial modes: analytic references, FD solver, gplugins-style API."""

import numpy as np
import pytest

import lightsim as ls
from lightsim import fem
from lightsim.fem import validation

um = 1e-6


@pytest.mark.parametrize(
    "case",
    ["modes_slab", "modes_fiber", "modes_strip_vs_fd", "modes_bend_loss", "modes_plasmon", "modes_lossy_perturbation", "eo_uniform_field"],
)
def test_validation_case(case):
    rep = validation.CASES[case]()
    assert rep.passed, rep.summary()


def _strip_mesh(h=0.02 * um):
    g = fem.Geometry().add(fem.Rectangle(-1.25 * um, -1.11 * um, 1.25 * um, 1.11 * um), "clad", "SiO2", mesh_order=5)
    g.add(fem.Rectangle(-0.25 * um, -0.11 * um, 0.25 * um, 0.11 * um), "core", "Si", size=h, mesh_order=1)
    return g.mesh(default_size=0.1 * um)


def test_mode_object_and_profile_for_fdtd():
    m = _strip_mesh()
    modes = fem.solve_modes(m, 1.55e-6, 2, index={"Si": 3.4777, "SiO2": 1.444})
    te = modes[0]
    assert isinstance(te, ls.Mode) and te.te_fraction > 0.95
    assert abs(te.calculate_overlap(te) - 1) < 1e-9 and abs(te.calculate_overlap(modes[1])) < 1e-6
    assert 3.9 < te.group_index < 4.3 and 0.1 * um**2 < te.effective_area() < 0.3 * um**2
    assert te.E[0].shape == (len(te.info["u_nodes"]), len(te.info["v_nodes"]))
    # the profile of a lightsim simulation plane: it matches the FD mode of that plane
    sim = ls.Simulation(min=[0, -1.25 * um, -1.11 * um], max=[0.2 * um, 1.25 * um, 1.11 * um], mesh=ls.UniformMesh(20e-9), run_time=1e-15, background="ox")
    sim.add_medium(ls.Medium("ox", n=1.444))
    sim.add_structure(ls.Box([-1, -0.25 * um, -0.11 * um], [1, 0.25 * um, 0.11 * um]), ls.Medium("si_strip", n=3.4777))
    lo, hi = [0.1 * um, -1.25 * um, -1.11 * um], [0.1 * um, 1.25 * um, 1.11 * um]
    fd = ls.solve_modes(sim, 0, 0.1 * um, lo, hi, ls.C0 / 1.55e-6, num_modes=1)[0]
    prof = te.profile_for(sim, 0, 0.1 * um, lo, hi)
    for c in (0, 1):
        a = np.array(prof["e_re"][c]) + 1j * np.array(prof["e_im"][c])
        b = np.array(fd.profile["e_re"][c]) + 1j * np.array(fd.profile["e_im"][c])
        if np.linalg.norm(b) > 1e-3 * np.linalg.norm(a):
            corr = abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
            assert corr > (0.995 if c == 0 else 0.98), (c, corr)  # c = 1: the minor component
    assert prof["dims"] == fd.profile["dims"]


def test_group_index_holds_the_dispersion_of_the_materials():
    m = _strip_mesh(0.03 * um)
    lam = 1.55e-6
    te = fem.solve_modes(m, lam, 1)[0]  # silicon and silica from the library
    d = 2e-3
    lo, hi = (fem.solve_modes(m, lam * (1 + s * d), 1)[0].neff.real for s in (-1, 1))
    ng = te.neff.real - lam * (hi - lo) / (2 * d * lam)
    assert abs(te.group_index - ng) < 2e-3 * ng, (te.group_index, ng)
    assert te.n_group == te.group_index
    # indices given as constants have no dispersion: a lower group index
    n_si, n_ox = (ls.materials.refractive_index(k, lam).real for k in ("Si", "SiO2"))
    const = fem.solve_modes(m, lam, 1, index={"Si": n_si, "SiO2": n_ox})[0]
    assert abs(const.neff - te.neff) < 1e-9 and const.group_index < te.group_index - 0.1
    # a function of the wavelength counts as the library's formula does
    fn = fem.solve_modes(m, lam, 1, index={"Si": lambda w: ls.materials.refractive_index("Si", w), "SiO2": lambda w: ls.materials.refractive_index("SiO2", w)})[0]
    assert abs(fn.group_index - te.group_index) < 1e-9


def _tfln_rib(size=30e-9):
    # x-cut lithium niobate rib in silica: 150 nm film, 70 nm etch, 1 um wide at the top, 60 degree sidewalls
    g = fem.Geometry()
    g.add(fem.Rectangle(-2.5 * um, -1.5 * um, 2.5 * um, 0.0), "box", "SiO2", mesh_order=5)
    g.add(fem.Rectangle(-2.5 * um, 0.0, 2.5 * um, 1.4 * um), "clad", "SiO2", mesh_order=6)
    g.add(fem.Rectangle(-2.5 * um, 0.0, 2.5 * um, 0.08 * um), "slab", "LN", size=1.5 * size, mesh_order=2)
    g.add(fem.Trapezoid(0.0, 1.0 * um + 2 * 0.07 * um / np.tan(np.radians(60)), 1.0 * um, 0.08 * um, 0.15 * um), "core", "LN", size=size, mesh_order=1)
    return g.mesh(default_size=0.15 * um)


def test_three_wave_overlap_in_an_x_cut_film():
    from lightsim.xsection import uniaxial

    mesh = _tfln_rib()
    crystal = uniaxial("LiNbO3_o", "LiNbO3_e", (1.0, 0.0, 0.0))  # optic axis across the guide
    te = []
    for lam in (523.5e-9, 790e-9, 1550e-9):
        modes = fem.solve_modes(mesh, lam, 3, eps={"LN": crystal}, n_guess=2.24)
        te.append(next(m for m in modes if m.te_fraction > 0.5))
    p, s, i = te
    # the indices of S. Oh et al., arXiv:2611.37921: 1.977, 1.782, 1.543 and group indices 2.511, 2.217, 1.806
    assert abs(p.neff.real - 1.977) < 3e-3 and abs(s.neff.real - 1.782) < 3e-3 and abs(i.neff.real - 1.543) < 8e-3
    assert abs(p.group_index - 2.511) < 5e-3 and abs(s.group_index - 2.217) < 5e-3 and abs(i.group_index - 1.806) < 0.02
    # the tensor as numbers at one wavelength: the same index, and a group index without dispersion
    no, ne = (ls.materials.refractive_index(k, 523.5e-9).real for k in ("LiNbO3_o", "LiNbO3_e"))
    fixed = next(m for m in fem.solve_modes(mesh, 523.5e-9, 3, eps={"LN": (ne**2, no**2, no**2)}, n_guess=2.24) if m.te_fraction > 0.5)
    assert abs(fixed.neff - p.neff) < 1e-9 and fixed.group_index < p.group_index - 0.15

    film = ["slab", "core"]
    r = fem.three_wave_overlap(p, s, i, film)
    area = fem.overlap_area(p, s, i, film)
    assert abs(area - np.prod(r["norms"][:, 0]) / abs(r["overlap"]) ** 2) < 1e-12 * area
    assert 1.1 * um**2 < area < 1.4 * um**2, area
    # each mode carries 1 W, which for a TE mode is n_eff eps0 c / 2 int |E_x|^2 within a few percent
    eps0 = 8.8541878128e-12
    for m, n in zip(te, r["norms"]):
        assert abs(n[3] - 1) < 1e-6
        assert abs(m.neff.real * eps0 * ls.C0 / 2 * n[0] - 1) < 0.06
    # the ridge alone holds less of the product, the cladding adds to it
    assert fem.overlap_area(p, s, i, "core") > 2 * area
    assert fem.overlap_area(p, s, i, ["slab", "core", "box", "clad"]) < area
    # one product of components is a weight tensor with one entry
    w = np.zeros((3, 3, 3))
    w[0, 0, 0] = 1.0
    assert fem.three_wave_overlap(p, s, i, film, weight=w)["overlap"] == r["overlap"]
    assert abs(fem.three_wave_overlap(p, s, i, film, components="yyy")["overlap"]) < 1e-3 * abs(r["overlap"])
    # what cannot be computed is refused
    other = next(m for m in fem.solve_modes(_tfln_rib(40e-9), 1550e-9, 3, eps={"LN": crystal}, n_guess=2.2) if m.te_fraction > 0.5)
    with pytest.raises(ValueError, match="same mesh"):
        fem.overlap_area(p, s, other, film)
    with pytest.raises(KeyError, match="no region or material"):
        fem.overlap_area(p, s, i, "no such region")
    with pytest.raises(ValueError, match="x, y or z"):
        fem.overlap_area(p, s, i, film, component="q")
    tilted = uniaxial("LiNbO3_o", "LiNbO3_e", (0.6, 0.0, 0.8))  # the optic axis leaves the cross-section
    with pytest.raises(ValueError, match="propagation direction"):
        fem.solve_modes(mesh, 1550e-9, 1, eps={"LN": tilted})


def test_guided_modes_come_back_when_cladding_modes_do_not_converge():
    # A lithium niobate strip 200 nm wide at the top with 65 degree sidewalls, six modes asked for:
    # three are guided, the others lie in the cluster of cladding modes of the window, where the
    # eigen-solver may reach its limit of restarts. The guided ones are returned either way (this
    # case used to end with an error).
    import warnings

    from lightsim.xsection import uniaxial

    film, top = 0.15 * um, 0.2 * um
    base = top + 2 * film / np.tan(np.radians(65))
    g = fem.Geometry().add(fem.Rectangle(-1.6 * um, -1.3 * um, 1.6 * um, 1.3 * um + film), "clad", "SiO2", mesh_order=5)
    g.add(fem.Trapezoid(0.0, base, top, 0.0, film), "core", "LN", size=10e-9, mesh_order=1)
    mesh = g.mesh(default_size=0.08 * um)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        modes = fem.solve_modes(mesh, 523.5e-9, 6, eps={"LN": uniaxial("LiNbO3_o", "LiNbO3_e", (0.0, 1.0, 0.0))}, n_guess=2.0)
    assert len(modes) == 6 or (3 <= len(modes) < 6 and any("converged" in str(w.message) for w in caught))
    n_clad = ls.materials.refractive_index("SiO2", 523.5e-9).real
    guided = [m.neff.real for m in modes if m.neff.real > n_clad + 0.01]
    assert np.allclose(guided, [1.9012, 1.7382, 1.5098], atol=2e-3), guided


def test_bend_mode_shift_and_pml_leaky():
    m = _strip_mesh(0.03 * um)
    straight = fem.solve_modes(m, 1.55e-6, 1, index={"Si": 3.4777, "SiO2": 1.444})[0]
    g = fem.Geometry().add(fem.Rectangle(-2 * um, -2 * um, 3.5 * um, 2 * um), "clad", "SiO2", mesh_order=5)
    g.add(fem.Rectangle(-0.25 * um, -0.11 * um, 0.25 * um, 0.11 * um), "core", "Si", size=0.03 * um, mesh_order=1)
    mb = g.mesh(default_size=0.1 * um)
    bent = fem.solve_modes(mb, 1.55e-6, 1, index={"Si": 3.4777, "SiO2": 1.444}, radius=2 * um, pml={"right": 1.0 * um}, n_guess=straight.neff.real)[0]
    # a 2-um bend pushes the mode outwards: higher index at the reference radius, finite loss
    assert bent.neff.real > straight.neff.real
    assert 0 < bent.loss_db_per_m < 1e5


def test_gplugins_compute_cross_section_modes():
    gf = pytest.importorskip("gdsfactory")
    from gdsfactory.gpdk import LAYER_STACK
    from gdsfactory.technology import LayerStack

    from lightsim.fem import gplugins as gp

    gf.gpdk.PDK.activate()
    stack = LayerStack(layers={k: LAYER_STACK.layers[k].model_copy(deep=True) for k in ("core", "clad", "slab90", "box")})
    stack.layers["core"].thickness = 0.2
    modes = gp.compute_cross_section_modes("rib", stack, wavelength=1.55, num_modes=2, resolution_specs={"core": 0.03, "slab90": 0.06})
    assert len(modes) == 2 and isinstance(modes, gp.Modes)
    assert 2.45 < modes.n_effs[0].real < 2.55 and modes[0].te_fraction > 0.95
