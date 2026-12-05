"""Full-vectorial finite-element waveguide modes.

``solve_modes`` discretises Maxwell's equations on a cross-section mesh with
first-order Nedelec edge elements for the transverse field and P1 Lagrange
elements for the longitudinal one (the formulation of Vardapetyan and
Demkowicz, as in femwell), and finds the modes with a shift-invert Arnoldi
eigen-solver (Rust core). Permittivities may be complex (loss, metals) and
anisotropic (a full in-plane tensor plus eps_zz); perfectly matched layers
absorb leaky and radiating fields; a bend radius turns the problem into the
modes of a bent waveguide (conformal transformation), whose imaginary
effective index is the bend loss.

The modes are :class:`FemMode` objects, a subclass of
:class:`lightsim.modes.Mode`: ``neff``, ``freq``, ``te_fraction``, ``E`` and
``H`` (sampled on a regular grid, see ``info``) as for the finite-difference
solver, plus the fields anywhere (:meth:`FemMode.fields`), the group index
(with the dispersion of the materials), the effective area, overlaps, and
the profile a lightsim ``ModeSource`` or ``ModeMonitor`` takes
(:meth:`FemMode.profile_for`).

For second-order processes (second-harmonic, sum- and difference-frequency
generation, parametric down-conversion), :func:`three_wave_overlap` and
:func:`overlap_area` integrate the product of three modes of one mesh over
the nonlinear region.
"""

from __future__ import annotations

import math

import numpy as np

from ..modes import C0, ETA0, Mode
from . import _materials
from .mesh import Mesh

__all__ = ["FemMode", "solve_modes", "eps_from", "three_wave_overlap", "overlap_area"]


def eps_from(mesh: Mesh, wavelength: float, index=None, eps=None) -> np.ndarray:
    """Per-triangle permittivity (M, 4) = (eps_xx, eps_yy, eps_xy, eps_zz), complex.

    ``eps``: a dict ``{region or material: value}`` or a per-triangle
    array; a value is a scalar, ``(eps_xx, eps_yy, eps_zz)`` (diagonal),
    ``(eps_xx, eps_yy, eps_xy, eps_zz)``, a 3 x 3 tensor in the axes (x, y,
    propagation) that does not couple the propagation direction to the
    plane, or a function of the wavelength (m) that returns one of these,
    such as :func:`lightsim.xsection.uniaxial` for a crystal. ``index``: the
    same with refractive indices (scalars, or functions of the wavelength).
    Otherwise, and for regions missing from a dict, the index comes from
    lightsim's material library at ``wavelength``.
    """
    M = mesh.n_tris

    def row(v):
        if callable(v):
            v = v(wavelength)
        v = np.asarray(v, complex)
        if v.shape == (3, 3):
            if max(abs(v[0, 2]), abs(v[2, 0]), abs(v[1, 2]), abs(v[2, 1])) > 1e-12 * np.max(np.abs(v)):
                raise ValueError("a permittivity tensor that couples the propagation direction to the cross-section is not supported by the finite-element mode solver")
            if abs(v[0, 1] - v[1, 0]) > 1e-12 * np.max(np.abs(v)):
                raise ValueError("the in-plane permittivity tensor must be symmetric")
            return np.array([v[0, 0], v[1, 1], v[0, 1], v[2, 2]])
        v = np.atleast_1d(v).ravel()
        if v.size == 1:
            return np.array([v[0], v[0], 0, v[0]])
        if v.size == 3:
            return np.array([v[0], v[1], 0, v[2]])
        if v.size == 4:
            return v
        raise ValueError(f"a permittivity needs 1, 3 or 4 values or a 3 x 3 tensor, got {v.size} values")

    if eps is not None and not isinstance(eps, dict):
        a = np.asarray(eps, complex)
        if a.ndim == 1:
            return np.stack([a, a, 0 * a, a], 1)
        if a.shape == (M, 3):
            return np.stack([a[:, 0], a[:, 1], 0 * a[:, 0], a[:, 2]], 1)
        if a.shape == (M, 4):
            return a
        raise ValueError(f"eps array must be (M,), (M, 3) or (M, 4) for M = {M} triangles, got {a.shape}")
    if index is not None and not isinstance(index, dict):
        n = np.asarray(index, complex)
        return np.stack([n**2, n**2, 0 * n, n**2], 1)
    rows = []
    for t, (name, mat) in enumerate(zip(mesh.region_names, mesh.materials)):
        v = None
        if isinstance(eps, dict):
            for key in (name, mat):
                if key in eps:
                    v = row(eps[key])
                    break
        if v is None:
            n = None
            if isinstance(index, dict):
                for key in (name, mat):
                    if key in index:
                        n = index[key]
                        n = complex(n(wavelength) if callable(n) else n)
                        break
            if n is None:
                n = _materials.refractive_index(mat, wavelength, index if isinstance(index, dict) else None)
            v = row(n * n)
        rows.append(v)
    return np.asarray(rows, complex)[mesh.tags]


class FemMode(Mode):
    """A mode of :func:`solve_modes` (a :class:`lightsim.modes.Mode`).

    Extra attributes: ``mesh``, ``group_index`` (stored energy over power,
    with the dispersion of the materials that come from the library or are
    given as functions of the wavelength: the electric energy is weighted
    with ``d(omega eps)/d omega``; also stored as ``n_group``) and
    ``power`` (W, 1 after normalisation). ``beta`` (1/m) is the eigenvalue
    of the finite-element problem, ``wavelength`` and ``effective_area()``
    (m^2, ``(int |E|^2)^2 / int |E|^4``) are those of every
    :class:`lightsim.modes.Mode`.
    """

    def __init__(self, neff, freq, te_fraction, E, H, info, *, mesh, problem, x, beta, ints, group_energy=None):
        super().__init__(neff=complex(neff), freq=float(freq), te_fraction=float(te_fraction), profile={}, E=E, H=H, info=info)
        self.mesh = mesh
        self._problem = problem
        self._x = x
        self._beta = complex(beta)
        energy = ints[5] if group_energy is None else group_energy
        self.group_index = float(energy / ints[0]) if ints[0] != 0 else float("nan")
        self.n_group = self.group_index
        self._effective_area = float(ints[3] ** 2 / ints[4]) if ints[4] > 0 else float("nan")
        self.power = 1.0

    @property
    def beta(self) -> complex:
        """Propagation constant (1/m): the eigenvalue of the finite-element problem."""
        return self._beta

    def effective_area(self) -> float:
        """Effective mode area ``(int |E|^2 dA)^2 / int |E|^4 dA`` (m^2), from the element integrals."""
        return self._effective_area

    def __repr__(self) -> str:
        return f"<FemMode neff={self.neff.real:.6f}{self.neff.imag:+.2e}j TE={self.te_fraction:.2f} ng={self.group_index:.4f}>"

    # femwell-compatible names
    @property
    def n_eff(self) -> complex:
        """Effective index (femwell's name for ``neff``)."""
        return self.neff

    @property
    def tm_fraction(self) -> float:
        """1 - ``te_fraction``."""
        return 1.0 - self.te_fraction

    @property
    def loss_db_per_m(self) -> float:
        """Power loss (dB/m) from Im(neff): 20 log10(e) k0 Im(neff)."""
        return 20 / math.log(10) * 2 * math.pi / self.wavelength * self.neff.imag

    def calculate_propagation_loss(self, distance: float) -> float:
        """Loss in dB over ``distance`` (m)."""
        return self.loss_db_per_m * distance

    def fields(self, x, y):
        """``(E, H)`` at points (arrays in m): complex (..., 3) each, E in
        V/m and H in A/m for 1 W; NaN outside the mesh."""
        from .. import _core

        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        pts = np.ascontiguousarray(np.stack([x.ravel(), y.ravel()], 1))
        p = self._problem
        d = _core.fem_mode_fields(self.mesh.nodes, self.mesh.tris, self.mesh.tags, p["eps"], p["k0"], (self.beta.real, self.beta.imag), self._x, pts, p["pml"], p["bend"])
        return d["E"].reshape(x.shape + (3,)), d["H"].reshape(x.shape + (3,)) / ETA0

    def quadrature(self, degree: int = 4) -> dict:
        """Quadrature points, weights, triangle index, E and H (A/m) of the mode."""
        from .. import _core

        p = self._problem
        d = _core.fem_mode_fields(self.mesh.nodes, self.mesh.tris, self.mesh.tags, p["eps"], p["k0"], (self.beta.real, self.beta.imag), self._x, None, p["pml"], p["bend"], degree)
        d["H"] = d["H"] / ETA0
        return d

    def calculate_overlap(self, other: "FemMode") -> complex:
        """``1/2 int (E_self x H_other*) . z dA`` over the mesh (both modes on
        the same mesh); 1 for a mode with itself (unit power)."""
        if other.mesh is not self.mesh:
            raise ValueError("overlaps need both modes on the same mesh")
        a = self.quadrature()
        b = other.quadrature()
        e, h, w = a["E"], b["H"], a["weights"]
        return complex(0.5 * np.sum(w * (e[:, 0] * np.conj(h[:, 1]) - e[:, 1] * np.conj(h[:, 0]))))

    def calculate_confinement_factor(self, region) -> float:
        """Share of ``int |E|^2`` in the named region(s)."""
        q = self.quadrature()
        e2 = np.sum(np.abs(q["E"]) ** 2, 1) * q["weights"]
        mask = self.mesh.region_mask(region)[q["tri"]]
        return float(np.sum(e2[mask]) / np.sum(e2))

    def profile_for(self, sim, axis: int, position: float, min, max, offset=(0.0, 0.0)) -> dict:
        """The ``profile`` dict of lightsim's ``ModeSource`` / ``ModeMonitor``
        for a window of a :class:`lightsim.Simulation`, sampled from the FEM
        fields at the exact staggered positions the FDTD engine uses.

        The cross-section coordinates (x, y) of the mesh map to the plane's
        in-plane axes (u, v) as ``u = x + offset[0]``, ``v = y + offset[1]``;
        the propagation direction is +``axis``. For ``axis=1`` the in-plane
        axes (x, z) are left-handed around +y, so the mode's x maps to z and
        its y to x as in :func:`lightsim.solve_modes`.
        """
        from .. import _core

        spec = sim.geometry_json() if hasattr(sim, "geometry_json") else sim
        info = _core.plane_info(spec, int(axis), float(position), [float(v) for v in min], [float(v) for v in max], float(self.freq))
        un, vn = np.asarray(info["u_nodes"]), np.asarray(info["v_nodes"])
        nu, nv = int(info["dims"][0]), int(info["dims"][1])
        uc, vc = 0.5 * (un[:-1] + un[1:]), 0.5 * (vn[:-1] + vn[1:])
        swap = axis == 1
        k0 = 2 * math.pi * self.freq / C0

        def at(U, V):
            U, V = np.broadcast_arrays(U, V)
            if swap:  # plane (u, v) = (x, z); mode (x, y) = (z, x)
                return self.fields(V - offset[0], U - offset[1])
            return self.fields(U - offset[0], V - offset[1])

        Eu_pos = at(uc[:, None], vn[None, :nv])  # E_u and H_v positions
        Ev_pos = at(un[:nu, None], vc[None, :])  # E_v and H_u positions
        cu, cv = (1, 0) if swap else (0, 1)
        eu = np.nan_to_num(Eu_pos[0][..., cu])
        ev = np.nan_to_num(Ev_pos[0][..., cv])
        hv = np.nan_to_num(Eu_pos[1][..., cv])
        hu = np.nan_to_num(Ev_pos[1][..., cu])
        shift = np.exp(-1j * self.neff * k0 * info["h_offset"])
        hu_p, hv_p = hu * shift, hv * shift
        return {
            "neff": float(self.neff.real),
            "neff_imag": float(self.neff.imag),
            "dims": [nu, nv],
            "e_re": [np.real(eu).ravel().tolist(), np.real(ev).ravel().tolist()],
            "e_im": [np.imag(eu).ravel().tolist(), np.imag(ev).ravel().tolist()],
            "h_re": [np.real(hu_p).ravel().tolist(), np.real(hv_p).ravel().tolist()],
            "h_im": [np.imag(hu_p).ravel().tolist(), np.imag(hv_p).ravel().tolist()],
            "freq": float(self.freq),
            "h_offset": float(info["h_offset"]),
        }

    def plot(self, component: str = "Ex", part: str = "abs", ax=None, n: int = 300):
        """Plot one field component (``Ex``, ``Ey``, ``Ez``, ``Hx``, ...,
        ``E`` for |E|) on a regular grid (needs matplotlib)."""
        import matplotlib.pyplot as plt

        x0, y0, x1, y1 = self.info["window"]
        xs = np.linspace(x0, x1, n)
        ys = np.linspace(y0, y1, max(2, int(n * (y1 - y0) / (x1 - x0))))
        X, Y = np.meshgrid(xs, ys)
        E, H = self.fields(X, Y)
        if component in ("E", "H"):
            v = np.sqrt(np.sum(np.abs(E if component == "E" else H) ** 2, -1))
        else:
            v = (E if component[0] == "E" else H)[..., "xyz".index(component[1])]
            v = {"abs": np.abs, "real": np.real, "imag": np.imag}[part](v)
        if ax is None:
            _, ax = plt.subplots()
        im = ax.pcolormesh(xs * 1e6, ys * 1e6, v, shading="auto")
        plt.colorbar(im, ax=ax)
        ax.set_aspect("equal")
        ax.set_title(f"{component} neff={self.neff.real:.4f}")
        return ax


def _pml_spec(mesh: Mesh, pml, strength: float):
    if pml is None or pml is False:
        return None
    x0, y0, x1, y1 = mesh.bounds
    if isinstance(pml, (int, float)):
        t = [float(pml)] * 4
    elif isinstance(pml, dict):
        t = [float(pml.get(k, 0.0)) for k in ("left", "bottom", "right", "top")]
    else:
        t = [float(v) for v in pml]
    inner = [x0 + t[0], y0 + t[1], x1 - t[2], y1 - t[3]]
    return (inner, t, float(strength))


def solve_modes(
    mesh: Mesh,
    wavelength: float,
    num_modes: int = 2,
    index=None,
    eps=None,
    n_guess: float | None = None,
    radius: float | None = None,
    bend_axis_x: float = 0.0,
    pml=None,
    pml_strength: float = 3.0,
    boundary="pec",
    window=None,
    grid: int = 120,
    tol: float = 1e-10,
    keep_pml_modes: bool = False,
) -> list[FemMode]:
    """Waveguide modes of a cross-section mesh.

    Parameters
    ----------
    mesh : Mesh
        Cross-section mesh (x horizontal, y vertical, propagation along z).
    wavelength : float
        Vacuum wavelength (m).
    num_modes : int
        Number of modes, highest effective index first (near ``n_guess``).
    index, eps
        Materials (see :func:`eps_from`); default from the material library.
    n_guess : float, optional
        Effective index the eigen-solver targets; default 1.05 times the
        largest index (the modes of highest index come first).
    radius : float, optional
        Bend radius (m); the bend centre lies at ``x = bend_axis_x -
        radius``, so positive x is the outside of the bend. Give the mesh a
        PML on the outer side to see the radiation (bend) loss.
    pml : float, sequence or dict, optional
        Thickness of perfectly matched layers inside the mesh boundary:
        one value for all sides, ``(left, bottom, right, top)``, or a dict.
        ``pml_strength`` is the imaginary stretch at the outer edge.
    boundary : str, sequence or callable
        Outer boundary: ``"pec"`` (electric wall, default), ``"pmc"``
        (magnetic wall, the natural condition), or the sides that are PEC
        (``["left", "right"]``, a function of edge midpoints).
    window : (x0, y0, x1, y1), optional
        Region of the grid samples ``Mode.E`` / ``Mode.H`` (default: the
        mesh without its PML); ``grid`` points along the longer side.

    keep_pml_modes : bool
        With a PML, modes with more than half of ``int |E|^2`` inside the
        layers (PML and radiation modes) are dropped unless this is True;
        a bend makes the outer cladding look like a high index, so give
        ``n_guess`` near the expected index (e.g. the straight guide's).

    Returns a list of :class:`FemMode`, sorted by decreasing Re(neff):
    fewer than ``num_modes`` when PML modes were dropped, or, with a
    warning, when only the modes nearest ``n_guess`` converged (the others
    then lie in a cluster of nearly equal indices, such as the cladding
    modes of the window).
    """
    from .. import _core

    e4 = np.ascontiguousarray(eps_from(mesh, wavelength, index, eps), complex)
    # the group permittivity d(omega eps)/d omega = eps - lambda d eps/d lambda, by a centred difference
    # (equal to eps for materials given as constants)
    rel = 1e-3
    e4g = np.ascontiguousarray(e4 - (eps_from(mesh, wavelength * (1 + rel), index, eps) - eps_from(mesh, wavelength * (1 - rel), index, eps)) / (2 * rel), complex)
    k0 = 2 * math.pi / wavelength
    if n_guess is None:
        n_guess = 1.05 * float(np.sqrt(np.max(np.real(e4[:, [0, 1, 3]]))))
    if boundary == "pec":
        pec = mesh.boundary_edges()
    elif boundary == "pmc" or boundary is None:
        pec = np.zeros(0, np.int64)
    else:
        pec = mesh.boundary_edges(boundary)
    pmls = _pml_spec(mesh, pml, pml_strength)
    bend = (float(radius), float(bend_axis_x)) if radius is not None and np.isfinite(radius) else None
    d = _core.fem_modes(mesh.nodes, mesh.tris, mesh.tags, e4, k0, int(num_modes), float(n_guess), pec.tolist(), pmls, bend, float(tol), e4g)
    if len(d["beta"]) < min(int(num_modes), max(mesh.n_tris, 1)):
        import warnings

        warnings.warn(
            f"only the {len(d['beta'])} modes nearest n_guess = {n_guess:.4g} converged, of {num_modes} asked for: the others lie in a cluster that the "
            "eigen-solver separates slowly (such as the cladding modes below the guided ones). Ask for fewer modes, or move n_guess towards the ones that are missing.",
            RuntimeWarning,
            stacklevel=2,
        )
    problem = {"eps": e4, "k0": k0, "pml": pmls, "bend": bend}
    if window is None:
        window = tuple(pmls[0]) if pmls is not None else mesh.bounds
    x0, y0, x1, y1 = window
    nx = grid if (x1 - x0) >= (y1 - y0) else max(8, int(grid * (x1 - x0) / (y1 - y0)))
    ny = grid if (y1 - y0) > (x1 - x0) else max(8, int(grid * (y1 - y0) / (x1 - x0)))
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    pts = np.ascontiguousarray(np.stack([X.ravel(), Y.ravel()], 1))
    out = []
    freq = C0 / wavelength
    for beta, x, ints, group_energy in zip(d["beta"], d["x"], d["integrals"], d["group_energy"]):
        p = ints[0] / ETA0  # power of the raw vector (W)
        if not np.isfinite(p) or p == 0:
            continue
        s = 1 / math.sqrt(abs(p))
        x = x * s
        f = _core.fem_mode_fields(mesh.nodes, mesh.tris, mesh.tags, e4, k0, (beta.real, beta.imag), x, pts, pmls, bend)
        E = np.nan_to_num(f["E"])
        idx = np.argmax(np.abs(E[:, :2]).max(1))
        comp = int(np.argmax(np.abs(E[idx, :2])))
        ph = np.exp(-1j * np.angle(E[idx, comp]))
        x = x * ph
        E = (f["E"] * ph).reshape(nx, ny, 3)
        H = (f["H"] * ph / ETA0).reshape(nx, ny, 3)
        te = ints[1] / (ints[1] + ints[2]) if ints[1] + ints[2] > 0 else 0.5
        ints_n = np.array(ints) * np.array([s * s, s * s, s * s, s * s, s**4, s * s])
        info = {"u_nodes": xs, "v_nodes": ys, "window": (x0, y0, x1, y1), "Ez": E[..., 2], "Hz": H[..., 2], "solver": "fem"}
        out.append(FemMode(beta / k0, freq, te, (E[..., 0], E[..., 1]), (H[..., 0], H[..., 1]), info, mesh=mesh, problem=problem, x=x, beta=beta, ints=ints_n, group_energy=group_energy * s * s))
    if pmls is not None and not keep_pml_modes:
        x0i, y0i, x1i, y1i = pmls[0]
        kept = []
        for md in out:
            q = md.quadrature(2)
            e2 = np.sum(np.abs(q["E"]) ** 2, 1) * q["weights"]
            p = q["points"]
            inside = (p[:, 0] >= x0i) & (p[:, 0] <= x1i) & (p[:, 1] >= y0i) & (p[:, 1] <= y1i)
            md.pml_fraction = float(np.sum(e2[~inside]) / np.sum(e2))
            if md.pml_fraction < 0.5:
                kept.append(md)
        out = kept
    out.sort(key=lambda m: -m.neff.real)
    return out


_AXES = {"x": 0, "y": 1, "z": 2}


def three_wave_overlap(pump: FemMode, signal: FemMode, idler: FemMode, region, weight=None, components: str = "xxx") -> dict:
    """Overlap of three modes of one mesh in a second-order medium.

    ``pump`` is the wave of the highest frequency (``f_pump = f_signal +
    f_idler``: the second harmonic in second-harmonic generation, the sum in
    sum-frequency generation, the pump of parametric down-conversion), all
    three solved on the same mesh. ``region``: the region or material
    name(s) where the medium is nonlinear. The integrand is ``sum_abc
    weight[a][b][c] E_pump,a conj(E_signal,b) conj(E_idler,c)`` with a, b, c
    over (x, y, propagation); ``components`` names one product instead
    (``"xxx"``: three fields along x, as the TE modes of an x-cut film that
    use ``d33``). For a crystal, give ``weight`` as its nonlinear tensor in
    these axes divided by the coefficient the result is referred to.

    Returns ``overlap`` (complex, V^3/m for modes of 1 W) and ``norms``, a
    (3, 4) array with, per mode, ``int |E_x|^2``, ``int |E_y|^2``,
    ``int |E_z|^2`` over the mesh and the power (W).
    """
    from .. import _core

    modes = (pump, signal, idler)
    if any(m.mesh is not pump.mesh for m in modes):
        raise ValueError("the three modes must be solved on the same mesh")
    if any(m._problem["bend"] is not None for m in modes):
        raise ValueError("the overlap is that of straight waveguides: bent modes are not supported")
    if weight is None:
        if len(components) != 3 or any(c not in _AXES for c in components):
            raise ValueError(f"components names three field directions out of x, y, z, got {components!r}")
        w = np.zeros((3, 3, 3))
        w[tuple(_AXES[c] for c in components)] = 1.0
    else:
        w = np.asarray(weight, float)
        if w.shape != (3, 3, 3):
            raise ValueError(f"weight must be 3 x 3 x 3, got {w.shape}")
    mesh = pump.mesh
    mask = np.ascontiguousarray(mesh.region_mask(region), bool)
    if not mask.any():
        raise ValueError(f"no triangle of the mesh belongs to {region!r}")
    d = _core.fem_three_wave(
        mesh.nodes, mesh.tris, mesh.tags,
        [m._problem["eps"] for m in modes], [float(m._problem["k0"]) for m in modes],
        [(m.beta.real, m.beta.imag) for m in modes], [np.ascontiguousarray(m._x, complex) for m in modes],
        mask, w.ravel().tolist(), pump._problem["pml"],
    )
    norms = np.array(d["norms"], float)
    norms[:, 3] /= ETA0
    return {"overlap": complex(d["overlap"]), "norms": norms}


def overlap_area(pump: FemMode, signal: FemMode, idler: FemMode, region, component: str = "x") -> float:
    """Effective area (m^2) of a second-order interaction of three modes,

    ``A = prod_j int |E_j|^2 dA / |int_region E_pump conj(E_signal) conj(E_idler) dA|^2``,

    with one field component of each mode (the scalar approximation for
    modes of one polarisation: ``"x"`` for TE modes). The first integrals
    run over the whole cross-section, the last over the nonlinear
    ``region`` (names of regions or materials). It is the area in the
    efficiency of second-harmonic and sum-frequency generation and in the
    pair rate of parametric down-conversion
    (:func:`lightsim.quantum.lightsim_bridge.waveguide_spdc`).
    """
    if component not in _AXES:
        raise ValueError(f"component must be x, y or z, got {component!r}")
    r = three_wave_overlap(pump, signal, idler, region, components=component * 3)
    a = _AXES[component]
    return float(np.prod(r["norms"][:, a]) / abs(r["overlap"]) ** 2)
