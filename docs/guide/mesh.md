# Meshes: geometry-aware and adaptive

lightsim's grid is rectilinear: one list of node coordinates per axis. Four
mesh types build it:

| type | Python | what sets the cells |
|---|---|---|
| `uniform` | `UniformMesh(dx)` | one spacing per axis |
| `explicit` | `ExplicitMesh(x, y, z)` (`ExplicitMesh(x, y)` in 2-D) | the node lists you give |
| `auto` | `AutoMesh(wavelength, steps_per_wavelength, ...)` | the index of the medium of each structure, graded |
| `geometry` | `GeometryMesh(wavelength, steps_per_wavelength, ...)` | the geometry itself: faces, layers, gaps, metal edges, skin depths, graded |

`AutoMesh` keeps its rules unchanged, so existing simulations keep their
grids exactly. `GeometryMesh` is the one to use for new work, and the one the
adaptive driver (`Simulation.run_adaptive`) refines.

## The geometry-aware mesh

```python
import lightsim as ls
from lightsim.spec import um

# a silicon wire in oxide
sim = ls.Simulation(min=[0, -1.5 * um, -1.0 * um], max=[2 * um, 1.5 * um, 1.0 * um],
                    mesh=ls.GeometryMesh(1.55 * um, steps_per_wavelength=20), run_time=100e-15, background="sio2")
sim.add_structure(ls.Box([-1, -0.225 * um, -0.11 * um], [1, 0.225 * um, 0.11 * um]), "si")
print(sim.mesh_report())       # cells, smallest cell and why, time step, memory
sim.mesh_report().plot()       # cell size along each axis, coloured by rule
```

From the command line, without running anything:

```text
lightsim mesh spec.json [--json report.json] [--lines nodes.json]
```

The cells follow the finest of these rules, and neighbouring cells differ by
at most `grading` (1.3), the lines placed by the rules included:

* **Wavelength.** In every medium, `steps_per_wavelength` cells per
  wavelength at the *highest* frequency of interest (`wavelength` is the
  shortest vacuum wavelength; `frequency=` gives the highest frequency
  instead). A dispersive medium is taken at that frequency, not at its
  high-frequency permittivity. Conductors (PEC, a permittivity with a negative
  real part, or a loss tangent above one) take no wavelength rule inside:
  their fields decay from the surface.
* **Features.** Rays cast along each axis through all structures find every
  stretch of one medium between two others: layers, traces and the gaps
  between separate structures (a coupler gap, an electrode gap, a thin film
  under a waveguide). A stretch thinner than `feature_cells` cells of the
  wavelength rule gets `feature_cells` cells across. Unless you set it,
  `feature_cells` grows with the resolution: `max(3, round(3 *
  steps_per_wavelength / 20))`, i.e. 3 at the default 20 cells per
  wavelength, 6 at 40, 12 at 80, so that refining the mesh refines thin
  layers too (a value you give is used as given). Metal sheets cut the
  rays: the substrate between a strip and its ground plane is a layer. A
  stretch that ends on a PEC or PMC wall of the region is a layer too (a
  substrate on a ground wall); on a periodic axis the stretches at the two
  ends are one; a stretch that runs into an absorbing boundary is not a
  feature (the structure goes on into the layers). A perfect conductor
  that runs out to a PEC or PMC wall of the region (a metal block around a
  cavity) is not one either: no field enters it and its far side has
  none, so its thickness carries nothing; it keeps two cells across (or
  the cells of the wavelength rule where those are smaller). A metal wall
  with fields on both sides (a hollow body in open space, an iris) is
  still a feature, and so is a body with a surface impedance: its update
  reads the cells on the metal side of its face (with the coarser cells
  there the copper cavity below lost 1 to 1.5 % of its Q at 10 and 20
  cells per wavelength).
* **Faces.** A planar face between two dielectrics (box faces, slab tops and
  bottoms, polygon edges normal to an axis) sits at the *centre* of a cell by
  default (`face_lines="centre"`): the sub-pixel average then gives the
  field component normal to the face the harmonic mean of the two media in
  the cell it shares with them. `"node"` puts a mesh line on the face,
  `"free"` leaves faces where they fall. The default comes from both
  polarisations: the field normal to the faces and the field along them
  (results below, "Where dielectric faces go").
* **Metal edges.** At the edges of metal sheets and at the narrow faces of
  conductors (a strip's sides), the "thirds rule" puts lines one third of the
  local cell inside the metal and two thirds outside it, instead of a line on
  the edge (`metal_edges`): a staircased edge then sits where its singular
  field is represented best. A conductor thinner than two cells gets one
  line through its middle instead (it keeps a row of samples). A polygon
  sheet gets the rule at every edge normal to an axis, its inner ones too
  (the sides of a feed line that joins a patch, a notch), and the metal
  between such an edge and the polygon's next boundary is a feature: a
  patch and its feed line drawn as one polygon get the lines of the same
  metal drawn as two rectangles.
* **Metal faces.** A broad face of a perfect conductor at least two cells
  thick (wider than two cells of the medium in front of it along both other
  axes) gets a line *on* the face: the wall then sits exactly where it is (a
  cavity wall, a ground block). A closed metal body (`rf.Metal`) holds the
  samples on its surface; a plain PEC box holds `[min, max)`, so on its upper
  face the line goes 1e-4 of a wavelength step inside, where it is held. The
  thirds rule there would put the wall a third of a cell inside the metal: on
  a copper cavity it moved TE101 by 2 to 2.5 % at any resolution, against
  2e-4 to 9e-4 with the line on the face.
* **Skin depth.** Inside a bulk conductor whose fields enter the grid (a
  medium of finite conductivity, a Drude or Lorentz metal), a band of two
  skin depths under each surface gets `skin_depth_cells` (2) cells per skin
  depth. A metal body with a surface impedance (`rf.Metal` with a
  conductivity) gets none: its surface impedance stands for the skin and no
  field enters it. The report names it ("surface impedance"). A band under
  copper at 10 GHz would cost 0.33 um cells: on the copper cavity below, 1.6 M
  cells and a 2.9 fs step instead of 8 k cells and 1.9 ps.
* **Planes.** Sheet planes (`Sheet` and `rf.MetalSheet`: a metal sheet goes to
  the nearest node plane, so the plane must be one), the two ends of the gap
  of a lumped port, and the planes of mode sources, mode monitors and flux
  monitors become mesh lines (`snap`). A lumped port that is a line or a
  sheet (a probe, an edge feed) gets lines through it as well, placed like
  the ends of a gap, before the metal edges: the port goes to the nearest
  node plane, and the thirds rule of a strip that ends on an edge-fed port's
  plane would otherwise leave no line there (the strip's end then sits on
  the port's line).
* **Explicit refinement.** `overrides` (boxes with a largest cell per axis,
  as for `AutoMesh`), `refine` (ranges of one axis with a largest cell; the
  adaptive driver writes these) and `lines` (extra lines per axis).
* **Guard.** No automatic rule asks for a cell below `min_step`. By default
  it is the finest wavelength-rule step divided by 50, and by 1000 for gaps
  next to a conductor (a radio-frequency gap a thousandth of a wavelength
  wide sets the fields; a dielectric sliver that thin is better left to the
  sub-pixel average, and a metal layer that thin, copper on a board,
  becomes a single line like a sheet).
* **No slivers.** Lines closer than half the local target cell are merged
  (a line the user or a sheet asks for wins over the others; the two ends of
  the region always stay). One cell much smaller than its neighbours would
  set the time step of the whole grid; the lines the rules place on purpose
  (a face at a cell centre, the thirds rule) are a whole cell apart, and two
  rule placements that would crowd each other (an electrode face and the film
  face it sits on) keep the higher-priority one: metal edges and faces, then
  dielectric faces, then the planes of mode sources and monitors. No cell is below half the target cell
  of its place, except between two lines the simulation itself puts closer
  (region ends, sheet planes, port ends, user lines).
* **Grading.** Neighbouring cells differ by at most `grading`, everywhere.
  Between two fixed lines the cells follow the spacing function, and the
  cell count of a stretch is rounded to the nearest whole number when that
  keeps the cells within 20 % of it (a short stretch stays one cell instead
  of two half cells); where that rounding breaks the bound against a
  neighbour, the stretch is filled again without it, with the smaller cell
  as a target. The unit tests check the bound and the half-cell floor on
  210 meshes (gradings 1.1 to 2, the three face placements, sheets, ports,
  closed bodies, skin bands, random scatters of boxes).

`symmetry` names mirror planes as for `AutoMesh`; without one, an axis whose
rules are mirror symmetric about the centre of the region is built symmetric
about it.

### Radio-frequency structures

Metal sheets, lumped ports and closed metal bodies (`lightsim.rf`) need no
hand-made mesh: the geometry mesh puts the lines where they must be (sheet
planes, port gaps, the thirds rule at strip and patch edges, lines on the
walls of metal bodies). Results against the hand-made meshes of the RF
validation cases (`benchmarks/mesh/rf_lines.py`, `rf_patch.py`):

| case | mesh | cells | result | error |
|---|---|---|---|---|
| microstrip Z0 (eps_r 2.2, h 0.794 mm, w 2.46 mm; port-mode solve) | uniform w/24, h/12 (validation case) | 41 472 in the port plane | 49.18 ohm | -1.4 % |
| | uniform w/96, h/48 | 663 552 | 49.80 ohm | -0.13 % |
| | geometry, 10 GHz, defaults | 390 | 50.46 ohm | +1.2 % |
| | geometry, 10 GHz, 24 feature cells | 3 410 | 50.08 ohm | +0.42 % |
| copper cavity TE101 frequency / Q (surface impedance) | uniform, 24 cells along a (validation case) | 13 328 | | -2.9e-4 / +6.7e-4 |
| | geometry, 20 cells per wavelength | 8 008 | | -8.7e-4 / +1.4e-3 |
| | geometry, 40 cells per wavelength | 56 784 | | -3.2e-4 / +3.3e-4 |
| probe-fed patch, frequency of the S11 minimum | uniform 1 mm (x, y), substrate / 4 (z) | 15.8 M | 2.4098 GHz | -2.1 % |
| | uniform 0.5 mm, substrate / 8 | 127 M | 2.4348 GHz | -1.05 % |
| | geometry, 3 GHz, 20 cells per wavelength | 0.12 M | 2.4444 GHz | -0.66 % |
| | geometry, 40 cells per wavelength | 0.71 M | 2.4596 GHz | -4.0e-4 |
| | geometry, 80 cells per wavelength | 5.0 M | 2.4605 GHz | -5.8e-5 |
| | adaptive (from 10 cells per wavelength to its tolerance 2e-3, check pass) | 0.46 M | 2.4564 GHz | -1.7e-3 |

Microstrip errors against Hammerstad and Jensen's closed form; both mesh
series converge to +0.3 % (the walls of the box), so the geometry mesh with
24 feature cells is within 0.13 % of the converged value, on 200 times fewer
cells than the finest uniform mesh. Patch errors against 2.4606 GHz, the
limit of geometry meshes with 12 feature cells given at 40 and 80 cells per
wavelength. The patch converges with the geometry mesh's defaults because
the feature cells grow with `steps_per_wavelength` (3, 6 and 12 across the
substrate at 20, 40 and 80): with 3 at every setting it stalled 0.2 % low,
the fringing field under the patch edges needing the substrate resolved.
The growing feature cells also refine the cavity's 3 mm copper walls,
which no field enters: at 40 cells per wavelength they get 6 cells and cut
the time step by a third (56 784 cells and 0.95 ps, against 40 128 and
1.41 ps with 3). That is kept on purpose for a surface impedance, whose
update reads the cells behind the face (with the coarser cells its Q lost 1
to 1.5 % at 10 and 20 cells per wavelength); the walls of a perfect
conductor that runs out to the region's walls take two cells (see
Features). The 0.5 mm uniform run took 142 s on one RTX PRO 6000
(73.5 s on two, the same result to the last bit), the geometry runs 0.5 to
11 s. openEMS on the same mesh lines puts the resonance within 1.4e-4 (20 cells per wavelength) and 5.9e-5
(40) of lightsim. With lines on the strip edges instead of the
thirds rule the microstrip is 10 % off at 3 feature cells and 0.7 % at 48.

### Where dielectric faces go

`benchmarks/mesh/face_placement.py` measures the effective index of guided
modes on the FDTD grid (the rasterised, sub-pixel-smoothed permittivity the
run uses) with the three placements, for the field normal to the faces and
the field along them: a 220 nm silicon slab (2-D, exact dispersion), the
480 x 220 nm silicon wire and the 1000 x 400 nm nitride wire of the
sub-pixel study (TE0: the field mostly normal to the side walls and along the
top and bottom; TM0 the other way round; Richardson limits of a conforming
mode solver). Largest error of the two polarisations:

| structure | cells per wavelength | `node` | `centre` | `free` |
|---|---|---|---|---|
| silicon slab | 20 | 1.2e-2 | **4.8e-3** | 1.3e-2 |
| | 40 | 3.2e-3 | **9.9e-4** | 3.6e-3 |
| silicon wire | 20 | 9.6e-3 | **2.8e-3** | 1.1e-2 |
| | 40 | 2.8e-3 | **3.5e-4** | 3.2e-3 |
| nitride wire | 20 | 1.4e-3 | **6.9e-4** | 9.2e-4 |
| | 40 | 3.6e-4 | 1.5e-4 | **1.3e-4** |

Lines on the faces are the worst placement for the field normal to them
(up to ten times the error of the centred faces) and no better for the field
along them; centred faces are the best or close to it in 12 of the 15
settings (cells per wavelength 10 to 40), for both polarisations. The
earlier study on uniform meshes (`benchmarks/subpixel`) agrees: with the
field normal to the faces the centred position was 17 times better than a
node, with the field along them a node was 1.6 times better than the centre,
and the worst of the two polarisations was smaller with the centred faces.

In a 3-D FDTD run of the silicon wire (TE0 and TM0 launched by a mode source,
the index from the phase between two mode monitors; one RTX PRO 6000) the
centred faces again give the smallest worst-case error from 14 cells per
wavelength up (40 cells: centre 1.4e-3, node 3.2e-3, free 2.9e-3). Lines on
the faces look best for TE0 alone (7e-4 at 40 cells), but only because their
negative cross-section error cancels the positive grid dispersion of the
propagation: with cells along the guide three times finer, which removes
most of the dispersion, TE0 with lines on the faces is off by 4.8e-3 at 20
cells per wavelength (centred: 2.9e-3), as in the cross-section.

### Time step and stability

The update uses one time step for the whole grid,
`dt = courant / (c sqrt(sum_a 1 / dmin_a^2))` with `dmin_a` the smallest
cell along axis `a` and `courant = 0.99`, lowered further for dispersive
poles and conducting sheets. On a graded mesh this is conservative: by
Gershgorin's theorem the curl-curl operator of the Yee scheme on a
non-uniform grid has its eigenvalues below `sum_a 4 / (h_left h_right)`
(the two cells next to a node), which never exceeds `sum_a 4 / dmin_a^2`.
`benchmarks/mesh/cfl.py` checks this numerically: it builds the discrete
operator with the primal and dual spacings the update uses and computes its
largest eigenvalue. The exact largest stable step divided by the step the
code takes:

| mesh | worst ratio of neighbouring cells | exact / code |
|---|---|---|
| uniform | 1.0 | 1.03 |
| graded 1.1, 1.3, 1.5, 2.0 | 1.1 to 2.0 | 1.14, 1.21, 1.24, 1.29 |
| a 0.05 cell between cells of 1 | 20 | 4.37 |
| thirds rule at a metal edge, graded 1.3 | 1.6 | 1.12 |

The formula was safe in every case; it is most pessimistic for slivers,
which the mesher avoids for that reason (no cell below half the target cell
of its place).

**Opt-in rules.** `Simulation(time_step_rule=...)` takes a step closer to
the exact one; the default (`"smallest_cells"`) is the formula above and
changes nothing. Both opt-in rules are proven upper bounds of the largest
eigenvalue, so they are as safe as the default (`mesh::stability` in the
core holds the proof): the curl-curl operator is bounded by the vector
Laplacian, which on a rectilinear grid splits into one-dimensional second
differences per component and axis whose eigenvalues add.

* `"graded"`: the largest eigenvalue of each one-dimensional operator of
  the actual mesh (a tridiagonal matrix, solved from above by bisection on
  its Sturm count; the boundaries can only lower it), all media taken as
  vacuum like the default. It sees that the smallest cells sit next to
  larger ones.
* `"media"`: per E sample, the Gershgorin row of that Laplacian divided by
  the sample's permittivity (the sub-pixel average the update uses), and
  the larger of that and the `"graded"` step. Small cells inside a dense
  medium, which the wavelength rule makes small because of that medium, no
  longer set the step of the whole grid.

Where another part of the update has its own step limit, the rules give way
to the default and the mesh report says why: dispersive poles, conducting
sheets, surface impedances, conformal metal, fixed-angle runs (tensor and
plug-in media take `"graded"` for `"media"`). `lightsim mesh` and
`sim.mesh_report()` print the step each rule would give. Against the exact
step (`cfl.py rules`: the largest eigenvalue of `M_eps^-1 C_H C_E` on small
meshes in a PEC box, the permittivity of every sample as the update uses
it), the step each rule takes:

| mesh | exact / default | `"graded"` / default | `"media"` / default | exact / `"media"` |
|---|---|---|---|---|
| uniform, vacuum | 1.016 | 1.011 | 1.011 | 1.005 |
| graded 1.1 / 1.3 / 1.5 / 2.0, vacuum | 1.128 / 1.194 / 1.228 / 1.274 | 1.083 / 1.112 / 1.125 / 1.141 | the same | 1.04 to 1.12 |
| a 0.05 cell between cells of 1, vacuum | 4.33 | 4.33 | 4.33 | 1.001 |
| thirds rule at a metal edge, graded 1.3 | 1.104 | 1.103 | 1.103 | 1.001 |
| silicon block in oxide, geometry mesh at 10 cells per wavelength | 1.556 | 1.029 | 1.460 | 1.066 |
| silicon wire and nitride film, graded 2.0 | 1.233 | 1.032 | 1.096 | 1.124 |
| silicon slab in air, lines on the faces | 1.088 | 1.026 | 1.026 | 1.060 |

(Steps without the Courant factor, which multiplies all of them alike; the
last column, never below 1, is the safety margin of the rule.) On the ring
resonator of the benchmarks at 20 cells per wavelength `"media"` takes a
step 1.44 times the default: the oxide inside the ring, meshed as finely
as the silicon, then sets it. Runs of 1e6 steps from a broadband start at
the `"media"` step (these scenes and the vacuum meshes of the table, in a
PEC box and with CPML) show no growth on the CPU engine, one RTX PRO 6000
and one GB10, and the same energy ratios as at the default step; the PEC
boxes stay flat to 3e6 steps at both steps. (Beyond 1e6 steps the CPML
runs gain energy at the default step as well, up to 28 times by 3e6 on the
graded mesh, with or without the CPML's `alpha` term: the absorbing
layer's, not the time step's; its cause is not identified yet.) Long runs from a broadband start (two dipole pulses reaching
the top of the grid's band) at the step the code picks show no growth of the
field energy, on the CPU engine, one RTX PRO 6000 and one GB10: graded
meshes (ratio 2) and slivers for 1e5 and 1e6 steps, and geometry meshes with
their own boundaries for 1e5 steps (a microstrip on a ground wall with a
metal sheet, the probe-fed patch with its sheets and port, gold electrodes
with skin bands, a cavity in a copper body, a wire, film and strip scene
graded 2.0), the strip scene and the microstrip for 1e6 steps on a GB10
(results in the benchmarks). One exception, which is not the mesh's: the
cavity in a copper body with a surface impedance (`rf.Metal` with a
conductivity) gains energy slowly after about 7e5 steps on several meshes
(a uniform 1 mm mesh too) at the default Courant fraction, and not with the
same body as a perfect conductor (see `cfl_sibc.py` in the benchmarks).

### The mesh report

`sim.mesh_report()` (Python) and `lightsim mesh` (CLI) give the cells per
axis, the smallest cell, where it is and the rule that set it, the time step
the mesh implies (it follows the smallest cell), the worst ratio of
neighbouring cells, the guard and an estimate of the memory of the update.
For a geometry mesh every cell carries the rule that sized it, so a time
step that is smaller than expected can be traced to the gap, layer or edge
responsible. It also gives the number of steps of `run_time` and the step
the grid would allow without its smallest cells along the limiting axis (how
much faster the run would be if that constraint went). The report works for
every mesh type.

## Adaptive refinement

```python
# transmission of a thin silicon film at normal incidence, in 2-D
f0 = ls.C0 / (1.0 * um)
film = ls.Simulation(min=(0.0, -1.5 * um), max=(0.1 * um, 1.5 * um), mesh=ls.GeometryMesh(1.0 * um, 8),
                     run_time=80e-15, dimensions=2, polarization="te")
film.set_boundaries(x=(ls.PERIODIC, ls.PERIODIC), y=(ls.PML(), ls.PML()))
film.add_structure(ls.Box((-1.0, -0.06 * um, -1.0), (1.0, 0.06 * um, 1.0)), "si")
film.add_source(ls.PlaneWave(axis=1, position=1.0 * um, direction="-", polarization="Ex",
                             signal=ls.GaussianPulse(f0, 0.3 * f0)))
film.add_monitor(ls.FluxMonitor("t", 1, -1.0 * um, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), [f0]))

res = film.run_adaptive(lambda r: r.flux("t"), tolerance=0.02, max_passes=4)
print(res)            # one line per pass: cells, smallest cell, run time, change, error estimate
res.mesh              # the final mesh: reuse it for related runs
```

`max_cells=20_000_000` bounds the size of the refined grid in a 3-D run.

or `lightsim run spec.json --adapt flux:t --tolerance 1e-3 [--check-factor 1.5] --history passes.json`.

The driver starts from the simulation's geometry mesh (an `AutoMesh` is
converted to a `GeometryMesh` with the same settings; `start_steps` gives a
coarser first pass), runs, evaluates the outputs, and until the estimated
error is below `tolerance` refines where a local indicator says the error is:

1. An extra frequency-domain monitor records E and H over the region at one
   frequency (`freq`, default the centre of the first source's band), over
   the whole run or, with `ringdown=True`, from the moment the sources end
   (the ring-down of the modes: use it when the outputs are resonances).
2. For every axis, the components tangential to the planes normal to that
   axis give every cell a share of the error, in the energy norm: every
   sample weighted by the permittivity (E) or permeability (H) of its
   medium, so that the electric and magnetic halves count as the energy
   they hold and a standing wave gives an even share along its length.
   `indicator="restriction"` (default): the field minus its linear
   interpolation from the neighbouring lines (the difference between the
   solution and its restriction to a mesh without that line) divided by the
   spacing, `h^2 |f''|^2` per unit volume: the density of the dispersion
   error of the Yee scheme, whose relative frequency error for a resonance
   is `sum_a h_a^2 <|d_a^2 f|^2> / (24 k^2 <|f|^2>)`. `indicator="jump"`:
   the change of the field across each cell times the cell, `h^2 |f'|^2`
   per unit volume. A stencil whose samples lie in different media is left
   out: there the difference measures the jump or kink of the field at the
   interface (a curved interface crosses every axis, and the component
   normal to it jumps), which no refinement removes and the sub-pixel
   average already treats. On a rectilinear grid a refinement along one
   axis refines a whole slab, so the shares are summed over the planes
   normal to the axis: the indicator says which ranges of lines need more
   lines, which is what a rectilinear mesher can act on.
3. The cells with the largest shares, up to `fraction` (half) of the total
   over the three axes, get `factor` (half) of their size as a refinement
   range; the share is raised until the cell count grows by at least
   `min_growth` (25 %), so that every pass changes the mesh enough for the
   change of the outputs to mean something. A refinement first goes no
   lower than the smallest cell each axis already has, so the time step
   stays: refining the smallest cell multiplies the cost twice, by the
   cells and by the steps. Only when that cannot reach the growth target
   does a pass shrink the smallest cell. The budget `max_cell_steps` counts
   cells times steps, and every pass reports its time step, steps and
   cell-steps.

The error estimate of a pass is the largest of the relative change of the
outputs since the previous pass, the same change scaled by Richardson's rule
for a second-order scheme (divided by `g**(2/m) - 1`, `g` the growth of the
cell count, `m` the number of axes refined), and the geometric tail of two
successive changes.

That estimate alone can be fooled: refinement guided by the fields leaves
alone what it does not see, and when the accuracy is limited by something
local refinement does not touch (the treatment of a face, a staircased metal
edge, the effective length of a patch), the outputs stop changing between
passes while the error stays. So when it falls below `tolerance`, a **check
pass** confirms it: the mesh of that pass is refined everywhere by
`check_factor` (1.5; every size its rules ask for divided by it) and run once
more. The change between the two, divided by `check_factor - 1`, is the
error estimate of the finer run for any scheme of first order or better, and
it decides: below `tolerance` the loop stops with the check pass as its
result; otherwise it goes on refining from the finer mesh. In 3-D the check
pass costs about five times the pass it checks (3.4 times the cells, 1.5
times the steps); `check_factor=None` skips it.

Budgets: `max_passes`, `max_cells`, `max_cell_steps`, `max_seconds`. The
outputs are any callable of the results returning numbers (S-parameter
magnitudes, a resonance frequency, a flux, a far-field gain, a mode index).
The driver runs on any engine and device the simulation runs on (CPU, one or
several GPUs) and changes nothing when it is not used.

On the held-out devices of the benchmarks (one RTX PRO 6000; the slab on a
CPU) the loop reaches a slab mode index to 3e-4 with 228 cells (geometry
mesh 491, uniform 557), a grating's transmission to 3e-3 with 2.5 k cells
(uniform 4 k; the geometry mesh not at 40 cells per wavelength), a ring
resonator's resonance to 3e-4 with 58 k cells (geometry mesh 116 k) and on
to 3.7e-5 at 234 k, the TM010 resonance of a copper cylinder cavity with
conformal metal to 1e-4 with 18 k cells (geometry and uniform meshes 4e-4
and 3e-4 at 46 k and 173 k) and the probe-fed patch to its tolerance of
2e-3 with 0.46 M cells (1.7e-3; 3e-3 with 0.11 M, where the geometry mesh
needs 0.23 M). On the ring and the cylinder the change-based estimate
bounded the true error in 8 and 6 of 9 passes; at the grating's check pass
it was a factor 2 low: the grating's reference is right (a fixed-thickness
absorbing layer and meshes to 160 cells per wavelength confirm it to
3e-5), but the adaptive mesh being checked is not yet in the asymptotic
range, and refining it uniformly cut its error by 0.81 on the first step
where the check assumes at most 0.67. The check pass catches premature
convergence when the outputs move under uniform refinement (on the thin
film of the Python tests it moved the flux by 10 % after the passes had
said 0.9 %, and the loop went on), not when they move too little. Tables in
[`benchmarks/mesh/`](https://github.com/su3co/lightsim/tree/main/benchmarks/mesh).

Two earlier failures of the loop explain its present form. On the ring it
stalled near the geometry mesh's accuracy because its indicator saw only H
(it weighed `eta0 H`, which the engine stores in volts per metre like E,
by `eta0^2` again), because the near field of the two exciting dipoles
held 97 % of the indicator within two cells of them over the whole run,
and because a mesh without the ring's symmetry splits its pair of
counter-propagating modes by up to 2e-3, of which the benchmark took one.
The energy norm, `ringdown=True` and the interface rule above remove the
first two; the benchmark's output is now the mean of the pair.

## How other tools mesh

From their public documentation:

* **openEMS** (rectilinear FDTD) builds meshes from the geometry with helper
  functions: lines on important coordinates (`AddLine`, `SetLines`),
  smoothing between them with a largest ratio (`SmoothMeshLines`, ratio about
  1.5) and the 1/3-2/3 rule at metal edges; the documentation describes no
  refinement driven by an error estimate.
* **Tidy3D** (FDTD): its open-source mesher (`GradedMesher`) takes a step of
  `wavelength / index / min_steps_per_wvl` per structure, clipped to
  `[dl_min, dl_max]`, puts interval boundaries on structure bounding-box
  edges and grades between them (`max_scale`); `MeshOverrideStructure` boxes
  refine by hand, and a corner finder (`CornerFinderSpec`) refines at corners.
  No error-driven refinement in the mesher source.
* **Lumerical FDTD** documents an automatic non-uniform mesh with an
  accuracy setting, mesh override regions and conformal variants; its public
  knowledge base could not be read for this note.
* **HFSS** (finite elements) refines adaptively: it solves, estimates the
  error per element, refines and solves again until the S-parameters change
  by less than a set amount between passes (`MaximumPasses` is one of its
  setup properties).

lightsim's `GeometryMesh` is in the openEMS/Tidy3D family (deterministic,
from the geometry, with the thirds rule and gap detection), and
`run_adaptive` brings the HFSS idea to a rectilinear FDTD grid: passes until
the outputs converge, refinement where an error indicator points.

## Multiscale structures: graded mesh, hierarchy, subgrid

The multiscale case of `benchmarks/mesh/multiscale.py` is a bowtie antenna
1.2 mm long with a 5 um feed gap driving coplanar electrodes (10 um signal,
5 um gaps, 0.8 um thick) on 600 nm lithium niobate, 4.7 um oxide and
silicon, meshed for 100 GHz (PEC metal):

| route | cells (with absorbing layers) | smallest cell | dt | steps per 10 ps period | cell-steps for 100 ps |
|---|---|---|---|---|---|
| graded geometry mesh, electrodes resolved | 3.14 M | 0.17 um | 0.55 fs | 18 100 | 5.7e11 |
| coarse antenna only (guard 20 um), electrodes left to an electrostatic model | 1.41 M | 20 um | 39 fs | 257 | 3.6e9 |
| coarse antenna only (guard 5 um) | 1.86 M | 5 um | 9.6 fs | 1 050 | 1.9e10 |

The graded mesh fits easily in memory (0.18 GB; 0.5 GB with a resistive gold
skin band), but its 0.17 um cells set a time step 70 times smaller than the
coarse antenna's. The hierarchical route the electro-optic work uses (a
coarse full-wave antenna whose feed voltage drives an electrostatic model of
the electrodes) costs about 160 times fewer cell-steps; the direct graded
run is the reference it can be checked against, and is affordable on one
card: about 30 s for 100 ps on one RTX PRO 6000, 13 s on two, 4 minutes on a GB10 (throughput measured on the first round's mesh, `benchmarks/mesh/README.md`).

## Local subgridding (design note; not built)

A subgrid replaces a box of the coarse grid by a finer grid that steps at
`dt / r` (local time stepping), exchanging fields across the interface. It
removes the global Courant limit, which a graded mesh cannot: in the case
above every one of the 3.1 M cells marches at the 0.55 fs step set by the
0.17 um cells.

**Where it would beat the graded mesh.** When a small fine region sits in a
large domain: a graded rectilinear mesh refines whole slabs along each axis
and runs everything at the finest step; a subgrid refines only the box and
runs only the box at the fine step. For the multiscale case, a fine box
around the gaps (1.2 mm x 40 um x 10 um, cells 20 um x 1 um x 0.2 um,
120 k cells, 0.6 fs) inside the coarse antenna mesh (1.4 M cells, 39 fs)
needs about 2e10 + 4e9 = 2.4e10 cell-steps for 100 ps, against 5.7e11 for
the graded mesh: about 20 times less. A fine region that spans the domain
along one axis (a long waveguide) gains little.

**Stability.** The interface is where such schemes fail, often only after
many thousands of steps. Interpolating the missing tangential fields in
space and time (the early schemes) is not provably stable. The stable
families in the public literature: energy-conserving interfaces that keep
a discrete energy exactly, e.g. Huygens subgridding (Bérenger, IEEE
Trans. Antennas Propag. 2006), finite-element-based schemes with hanging
variables (Venkatarayalu et al., IEEE TAP 2007) and conservative,
provably stable subgridding (Chilton and Lee, IEEE TAP 2007); and
summation-by-parts operators with simultaneous-approximation-term
interfaces (SBP-SAT FDTD, a line of work by Cheng, Wang and coworkers in
IEEE TAP since about 2019), whose energy estimate holds for any refinement
ratio. All of them make the interface coupling the adjoint of itself in a
weighted inner product, so a discrete energy is conserved (closed cavity)
or non-increasing (with losses and absorbing layers).

**What a lightsim implementation would need.** A nested grid of odd ratio
(3 or 5) with a conservative or SBP-SAT interface; local time stepping with
the coarse step a multiple of the fine one; the fine box free of PML,
dispersive poles and sheets at first (each needs its own interface
treatment); sub-pixel smoothing and monitors on both levels; and a
two-level path through the CPU engine first, then the GPU kernels (the
fused kernels assume one step for the whole grid, so the fine box would be
a separate kernel launch per fine step). Proof and tests: write the
discrete energy, show that the interface terms cancel in it (the proof is
algebraic, as for the published schemes), then check it numerically as
`cfl.py` does for the graded mesh: the largest eigenvalue of the coupled
operator against the chosen steps, 1e6-step runs from random fields in a
closed PEC box with the energy constant to rounding, reflection from the
interface below 1e-3 for factor 3, and agreement with a uniformly fine run.

**Recommendation.** Do not build it yet. The graded mesh already fits the
multiscale case on one card, and the hierarchical route is about 160 times
cheaper than the direct run, where a subgrid would be about 20 times
cheaper, at the cost of a second engine path through every feature. Build
it when a measured case needs a direct full-wave run of a fine region in a
large domain that neither fits a graded mesh's time step budget nor splits
into a hierarchy (strong back-action of the fine region on the antenna).
