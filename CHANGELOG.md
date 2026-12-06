# Changelog

## Unreleased

- Windows: wheels for x86-64, with the CPU and the portable GPU backend
  (any GPU with a Vulkan driver). The Rust tests and the quantum validation
  run on Windows in CI as on Linux and macOS.
- Inverse design: a checkpoint read to resume an optimisation is closed at
  once. It stayed open, and on Windows the next checkpoint could not replace
  it (found by the first Windows CI run).
- The command ends quietly when the program reading its output stops early
  (`lightsim info | head`). Before, it ended with a panic and a Python
  traceback, because Python ignores SIGPIPE.
- CI runs the portable GPU kernels: the Linux test runners have a software
  Vulkan driver (Mesa's llvmpipe), on which the smoke test runs every
  simulation and compares it with the CPU.

## 0.1.2

- Sub-pixel smoothing: a cell that two or more bodies cut is composited from
  the geometry with the default weight too (the tent weight already did
  this). Before, a later body covered what lay under it in proportion to its
  own share of the cell, which is right only when it lies inside the earlier
  body: two bodies that share a face left a seam of the background in the
  cells the face cuts, and overlapping bodies whose faces coincide filled
  those cells too much. A 150 nm lithium niobate rib drawn as a slab with a
  ridge on top of it came out 0.008 (24 cells per wavelength) to 0.021 (14)
  low in mode index, and 0.003 to 0.010 high with the ridge drawn through
  the slab; both are now within 4e-4 and 2.3e-3 of the finite-element value
  and within 2e-4 of each other. Structures in which no two bodies meet in a
  cell give the same bits as before: 83 of the 86 validation cases are
  unchanged, and the lamellar grating on its substrate comes closer to RCWA
  (largest error of an order 0.57 % of the incident power before, 0.16 %
  now).
- `ExplicitMesh(x, y)` for a 2-D simulation: the invariant axis has no nodes
  and is left out (before, a third list had to be made up for it).
- Finite-element modes: when the eigen-solver reaches its restart limit, the
  modes that have converged are returned, with a warning that says how many
  were asked for (before, the call failed, for example when a guide has
  fewer guided modes than `num_modes` and the rest are a cluster of cladding
  modes).
- A grid whose field is larger than one buffer of a Vulkan or Metal device
  runs on that device in several slabs, by itself (before, it was refused
  unless the device was named several times, `vulkan:0,0`). An integrated
  GPU that shares the machine's memory can use all of it: 2.1 billion cells
  on a Radeon 8065S.
- Finite-element modes: the group index holds the dispersion of the
  materials (the electric energy is weighted with `d(omega eps)/d omega`);
  before, it left it out, which is 9 % of the group index of a lithium
  niobate film at 523 nm. A permittivity may be a function of the wavelength
  or a 3 x 3 tensor (`lightsim.xsection.uniaxial` for a crystal).
  `fem.overlap_area` and `fem.three_wave_overlap` integrate the product of
  three modes over the nonlinear region: the effective area of
  second-harmonic generation and of parametric down-conversion.
- Quantum sources: `WaveguideSpdc` (task `waveguide_source`,
  `lightsim_bridge.waveguide_spdc`) gives the poling period, the bandwidth,
  the walk-off, the pair rate and the pair number per pulse of a
  quasi-phase-matched waveguide in absolute terms, from its three guided
  modes, with the JSA and the heralding statistics. Its test reproduces the
  source of S. Oh et al., arXiv:2611.37921 (1.9 um, 216 GHz, 7.0 ps, 100 MHz
  at 35 uW).
- The command refuses a command that does not exist and an option no command
  has (exit status 2, nothing runs). Before, a misspelt `--device` ran the
  simulation on the default device, and a misspelt command printed the usage
  and ended as a success. `lightsim --help` prints the usage.

## 0.1.1

- A device name of the portable backend (`vulkan:0`, `metal:0`) means the
  same GPU for as long as the program runs: the driver is asked for its
  devices once. 0.1.0 asked at every call. On an NVIDIA GB10 (arm64 Linux,
  driver 580) the Vulkan driver stops reporting the GPU after about a dozen
  such requests in one process, and `vulkan:0` then named the next device,
  the software one. `cuda:0` and `device="auto"`, which takes CUDA on that
  machine, were not affected.
- Tests: on a GPU without double precision (Apple's, through Metal) the two
  gain-medium tests check that the run is refused with that reason, instead
  of failing.

## 0.1.0

The first release on PyPI: the FDTD engine on CPUs, on NVIDIA GPUs through
CUDA and on AMD, Intel, NVIDIA and Apple GPUs through Vulkan and Metal; mode
solvers, eigenmode expansion, finite elements, circuits, inverse design,
process design kits, fabrication Monte Carlo; quantum light
(`lightsim.quantum`); the Python package with the `lightsim` command.
