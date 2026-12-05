"""Bodies that meet in a cell: index of the TE0 mode of a rib on the FDTD grid, the rib drawn in three ways.

    on top    a slab and a ridge that stands on it (the two share a face)
    through   a slab and a ridge that reaches down through it (their lower faces coincide)
    layers    a slab and the ridge in two layers, one on the other

A cell that two bodies cut is composited from the geometry, so the three drawings are one structure. The reference is
the finite-element mode solver on the same cross-section. The rib: 150 nm of index 2.1784 in silica (1.4536), 80 nm
left beside a ridge 1 um wide, at 790 nm.

usage: python benchmarks/subpixel/shared_faces.py OUT.jsonl
"""
import json
import sys

import lightsim as ls
from lightsim import fem

um, nm = 1e-6, 1e-9
LAM = 0.79 * um
N_FILM, N_CLAD = 2.1784, 1.4536
SLAB, FILM, WIDTH = 80 * nm, 150 * nm, 1.0 * um
DRAWINGS = {
    "on top": [(0.0, SLAB, None), (SLAB, FILM, WIDTH)],
    "through": [(0.0, SLAB, None), (0.0, FILM, WIDTH)],
    "layers": [(0.0, SLAB, None), (SLAB, 115 * nm, WIDTH), (115 * nm, FILM, WIDTH)],
}
MESHES = {
    "auto, 14 per wavelength": lambda: ls.AutoMesh(LAM, steps_per_wavelength=14),
    "auto, 24 per wavelength": lambda: ls.AutoMesh(LAM, steps_per_wavelength=24),
    "uniform, 12.5 nm": lambda: ls.UniformMesh(12.5e-9),
    "uniform, 10 nm": lambda: ls.UniformMesh(10e-9),
}


def reference():
    g = fem.Geometry()
    g.add(fem.Rectangle(-4 * um, -2.5 * um, 4 * um, 2.5 * um), "clad", "clad", mesh_order=5)
    g.add(fem.Rectangle(-4 * um, 0.0, 4 * um, SLAB), "slab", "film", size=12 * nm, mesh_order=2)
    g.add(fem.Rectangle(-WIDTH / 2, SLAB, WIDTH / 2, FILM), "ridge", "film", size=8 * nm, mesh_order=1)
    modes = fem.solve_modes(g.mesh(default_size=0.12 * um), LAM, num_modes=2, index={"clad": N_CLAD, "film": N_FILM}, n_guess=N_FILM)
    return next(m for m in modes if m.te_fraction > 0.5).neff.real


def on_the_grid(mesh, drawing, weighting):
    sim = ls.Simulation(min=[0, -2 * um, -1.0 * um], max=[1 * um, 2 * um, 1.2 * um], mesh=mesh, run_time=1e-15, background="clad", subpixel_weighting=weighting)
    sim.add_medium(ls.Medium("clad", n=N_CLAD))
    film = ls.Medium("film", n=N_FILM)
    for z0, z1, width in DRAWINGS[drawing]:
        half = 1.0 if width is None else width / 2
        sim.add_structure(ls.Box([-1, -half, z0], [1, half, z1]), film)
    plane = (0, 0.5 * um, [0.5 * um, -1.8 * um, -0.8 * um], [0.5 * um, 1.8 * um, 1.0 * um])
    return ls.solve_modes(sim, *plane, ls.C0 / LAM, num_modes=1)[0].neff.real


if __name__ == "__main__":
    out = sys.argv[1]
    ref = reference()
    print(f"finite-element reference {ref:.5f}")
    print(f"{'mesh':26s} {'weight':5s} " + " ".join(f"{k:>18s}" for k in DRAWINGS))
    for mesh, make in MESHES.items():
        for weighting in ("cell", "tent"):
            n = {k: on_the_grid(make(), k, weighting) for k in DRAWINGS}
            with open(out, "a") as f:
                f.write(json.dumps({"mesh": mesh, "weighting": weighting, "reference": ref, "neff": n}) + "\n")
            print(f"{mesh:26s} {weighting:5s} " + " ".join(f"{v:.5f} ({v - ref:+.1e})" for v in n.values()), flush=True)
