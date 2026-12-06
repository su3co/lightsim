# Vulkan and Metal (AMD, Apple, Intel GPUs)

Besides the CUDA backend for NVIDIA GPUs, lightsim has a portable GPU backend
that runs on any GPU with a Vulkan driver (AMD, NVIDIA, Intel) and on Apple
GPUs through Metal. After this page you can build it, choose its devices and
know what it runs, how its results compare with the CPU engine and how fast
it is.

## How it works

The kernels are written in Rust (`kernels/spirv/`) and compiled to SPIR-V
with [rust-gpu](https://github.com/Rust-GPU/rust-gpu); the compiled modules are
part of the repository, like the CUDA backend's PTX. The crate
`lightsim-wgpu` runs them through [wgpu](https://wgpu.rs): on Vulkan
directly, on Metal after naga, wgpu's shader translator, has turned the
SPIR-V into Metal Shading Language.

A time step is one kernel where it can be (the fused step, the structure of
the CUDA backend's): it computes the new H and the new E of every cell of
the slab, reading the current fields and writing a second set of field
arrays, and the two sets swap after the step. Each workgroup marches along x
over a few planes of its (z, y) tile and recomputes the H of a one-cell
halo instead of waiting for its neighbours, and the update coefficients come
from a per-cell material index into a small table, so a step moves about
half the bytes of the split kernels. Sources, dispersive and nonlinear
corrections and monitors are separate kernels around it. A one-cell-thick
grid (2-D) has a step of its own that updates only the field set in use
(TE, TM or both). Complex fields (Bloch boundaries) run the 3-D step once
per part, real and imaginary, each dispatch reading the current fields of
both, as the CUDA backend does. Plans the fused step does not handle run a
sequence of separate kernels (the H update, the E update, the absorbing
layers, the sources, the media, the monitors), the structure of the CUDA
backend's split kernels: magnetic media, off-diagonal and complex tensors,
conformal metal, Bloch phases together with dispersive, nonlinear or gain
media, sheets or plug-ins (and Bloch phases on 2-D grids), and the
fixed-angle engine. `LIGHTSIM_FUSED=0` asks for the split kernels everywhere.
On Apple GPUs the 3-D fused kernel is slower than the split kernels (see
Speed), so Metal runs 3-D grids split unless `LIGHTSIM_FUSED=1`; the 2-D
step runs there.

Each submission to the GPU is kept to about 0.1 s of GPU time (measured as
the run goes), and the last kernel of each submission counts it: some
drivers reset a GPU job that runs for more than about two seconds without
telling the program, and the work of such a job is lost. A read-back that
finds fewer submissions completed than were made fails with an error that
says so.

## Devices

| Name | Runs on |
|---|---|
| `"vulkan"`, `"vulkan:0"` | The first Vulkan device |
| `"vulkan:1"` | The second Vulkan device |
| `"metal"`, `"metal:0"` | The first Metal device (macOS) |

The same names work in `Simulation.run(device=...)`, in the `--device`
option of the command-line program and in `LIGHTSIM_DEVICE` for the Python
tests. `lightsim info` (command line) and `lightsim.devices()` (Python) list
the devices with their index; the run statistics name the device and the API,
as in `vulkan:0 (AMD Radeon 8065S (RADV STRIX_HALO))`. Vulkan numbers devices
in the order of the loader, which can differ from the order of
`nvidia-smi` and may include a software device (llvmpipe); `lightsim info`
shows each device's PCI address. A driver is asked for its devices once, the
first time they are needed, so a name means the same device for as long as
the program runs.

In a build with this backend and no CUDA GPU, `device="auto"` (and the
command line without `--device`) picks the first Vulkan or Metal GPU, Metal
first on macOS. In a build with CUDA support CUDA stays the default; an
NVIDIA GPU can run either backend, and CUDA is the faster one there.

## What runs

Every feature of the validation suite runs: the Yee update on uniform and
non-uniform grids, CPML, adiabatic absorbers, periodic, Bloch, PEC and PMC
boundaries, all sources and monitors, dispersive, conductive, magnetic and
nonlinear media (with Raman and gain media), off-diagonal, oriented and
gyrotropic tensors, complex permittivity tensors, zero-thickness sheets, RF
conductors with surface impedance, conformal metal, lumped ports, material
plug-ins (run on the host, as on CUDA) and the fixed-angle engine.

### Validation

`lightsim validate --device vulkan:0` (or `metal:0`) runs the 86 cases of
[Validation](../validation.md) with the tolerances the CPU engine and the
CUDA backend meet:

| Device | API | Cases passed | Values within tolerance |
|---|---|---|---|
| AMD Radeon 8065S (integrated, Strix Halo, RDNA 3.5), Mesa RADV | Vulkan | 86 / 86 | 858 / 858 |
| NVIDIA RTX PRO 6000 Blackwell, NVIDIA driver | Vulkan | 86 / 86 | 858 / 858 |
| Apple M1 Pro | Metal | 84 / 86 | 824 / 858 |

The Vulkan rows hold with the fused and with the split kernels. On Metal
the two gain-medium cases are refused (no double precision, see below).

One device is known not to work: on an NVIDIA GB10 (arm64 Linux, NVIDIA
driver 580) the first submission through Vulkan does not complete. A run on
`vulkan:0` there ends at once with an error that says so and names `cuda:0`,
which works on that machine and is what `device="auto"` takes
(`LIGHTSIM_VULKAN_ANYWAY=1` runs it all the same, to try another driver).
Compared value by value with the CPU engine, the largest difference is about
a third of a check's tolerance (a plug-in check with a tolerance of 2e-5)
and below a thousandth of the tolerance for most cases; the differences are
rounding (single precision, fused multiply-adds, another order of the energy
sums). Split over two RTX PRO 6000s (`vulkan:1,0`) every case passes too.

The Python suite (`LIGHTSIM_DEVICE=vulkan:0 pytest python/tests`), the
gradient-engine tests included, passes with the wheel of 0.1.0 on the Radeon
and on the RTX PRO 6000 through the NVIDIA Vulkan driver (552 passed, 28
skipped on each), and on an Apple M4 Pro through Metal (550 passed, 30
skipped: there the two gain-medium tests check that the run is refused with
the no-double-precision error, and stop). The skips are tests of optional
packages that were not installed, of GPUs the machine has not, and of the
double-precision build.

A driver problem found on the way: the NVIDIA Vulkan driver (615.71.09)
compiled the oriented-pole update wrongly where it picked the order of the
field components with a three-way branch on the component's axis (E_y and
E_z drove their poles with another component's order; an S-matrix objective
through such a medium came out 0.81671 instead of 0.81526). The kernel now
forms that order with exact 0/1 weights instead of a branch, and the
validation case `oriented_mixed_axes` (a pole along (1, 1, 1)/√3 in a finite
slab, checked against the x ↔ z mirror symmetry of the scene) catches it:
with the old kernel the RTX PRO 6000 through Vulkan breaks the symmetry by
0.5 to 1.0 of the peak field against a tolerance of 1e-4.


### Gradient engines

The gradient engines of `lightsim.autodiff` (the persistent S-matrix session
and reverse mode through the time loop) and the `"native"` and `"reverse"`
engines of `lightsim.invdes` run on these devices too:
`GradientSession(..., devices="vulkan:0")`,
`ReverseSession(..., device="metal:0")`. They are the CUDA engine's
structure with kernels of their own (see [Gradients inside the
engine](../modules/autodiff.md#portable-gpu-backend-vulkan-metal)): the
forward runs use the fused step where the plan allows it, the reverse pass
reconstructs the forward fields with the split kernels and steps the adjoint
with the transposed absorbing layers, and every submission stays bounded as
in a plain run. With `device="auto"` (or `devices="auto"`) they take the
first CUDA GPU, else the first Vulkan or Metal GPU (Metal first on macOS),
else the CPU, as plain runs do; a simulation the portable backend cannot run
(gain media on a GPU without double precision, more poles than its kernels
unroll) then runs on the CPU, with a note on stderr.

Not on this backend yet: time reversal as a backend operation (the Rust
tests' `reverse_e` / `reverse_h`; the gradient engines reverse the fields
their own way). A medium may have at most 16 poles (the kernels unroll their
pole loops). Several devices of one machine (`"vulkan:0,1"`) split the domain
in x-slabs with halos copied through the host (see Speed), and one device
takes several slabs by itself when a field is larger than one of its buffers
(see Memory).

## Precision

Fields, coefficients and monitors are single precision, as on CUDA. The gain
media keep their populations in double precision: their kernels are a second
module, loaded only on GPUs with double precision (AMD and NVIDIA through
Vulkan). Metal has no double precision at all, so the gain media do not run
on Apple GPUs; everything else does.

## Memory

wgpu limits one buffer binding to 2 GiB on the drivers measured here, so one
field component in one piece holds at most about 536 million cells (for
example 800³). A larger grid is cut into slabs along x, each small enough,
on the same device: nothing has to be asked for, and the result is that of
one piece (a test runs a wire in three slabs on one device against one
piece). The memory of the device is then the limit. An integrated GPU that
shares the machine's memory runs grids far beyond 2 GiB a field this way:
on the Radeon 8065S below, 2048 x 1024 x 1024 cells (2.1 billion) take
128 GB and run at 2.9 billion cell updates per second, against 3.3 billion
for a grid in one piece and 1.1 billion on that machine's 32 CPU threads.
What slabs along x cannot help is a single y-z section larger than a buffer
(more than 536 million cells in one plane); such a run is refused with that
reason. `LIGHTSIM_WGPU_MAX_BUFFER` (bytes) sets a smaller limit than the
driver reports.

## Speed

Throughput in billions of cell updates per second (single precision, the
`lightsim bench` scenes: a box with absorbing layers and a dipole, the same
box with a gold sphere, a box with Bloch boundaries along x and y (complex
fields: two parts per cell) and absorbing layers along z, a box filled with
a rotated uniaxial crystal, and a 2-D box of 2048² cells), best of two
repetitions. "Split" is `LIGHTSIM_FUSED=0`; the rotated crystal always runs
split.

| Scene | Radeon 8065S, split | Radeon 8065S, fused | Same machine's CPU (Ryzen AI Max+ PRO 495, 32 threads) |
|---|---|---|---|
| vacuum, 256³ cells | 1.47 | 3.38 | 0.89 |
| vacuum, 384³ | 1.93 | 3.46 | 1.04 |
| gold sphere (Drude-Lorentz poles), 256³ | 1.39 | 2.99 | 0.55 |
| Bloch box, 256³ | 0.82 | 1.87 | |
| Bloch box, 384³ | 1.08 | 1.88 | |
| rotated crystal (off-diagonal tensor), 192³ | 0.78 | 0.78 | 0.014 |
| 2-D, TE | 1.91 | 8.37 | |
| 2-D, TM | 1.92 | 8.29 | |
| 2-D, TE and TM | 1.92 | 3.34 | |

The integrated Radeon shares the CPU's memory, and an FDTD step is limited by
memory bandwidth: the fused step, which moves about half the bytes per cell,
is 1.7 to 2.3 times as fast as the split kernels on 3-D boxes and 3.3 to 5.4
times as fast as the 32 CPU threads; the 2-D step updates only the field set
in use. On the tensor scene the CPU engine's coupling loop is serial.

The same backend on an NVIDIA RTX PRO 6000 Blackwell (through the NVIDIA
Vulkan driver), against the CUDA backend on the same card:

| Scene | Vulkan, split | Vulkan, fused | CUDA, split | CUDA, fused |
|---|---|---|---|---|
| vacuum, 256³ | 14.1 | 24.2 | 15.7 | 24.1 |
| vacuum, 384³ | 14.7 | 25.9 | 16.3 | 25.8 |
| gold sphere, 256³ | 13.3 | 22.0 | 14.6 | 22.0 |
| Bloch box, 256³ | 7.9 | 12.9 | 9.0 | 10.5 |
| Bloch box, 384³ | 8.1 | 13.6 | 9.1 | 11.0 |

The fused step runs as fast as the CUDA backend's fused kernel on this card
(the split kernels: 90 % of CUDA's split kernels); with Bloch boundaries,
where both run the step once per part, it is 1.2 times as fast. Its launch shape changes
only its speed, never its results: every tile from 32 x 8 to 128 x 8 cells is
within 0.5 % of the best with chunks of 2 x-planes, and up to 16 % slower
with 16-plane chunks; `LIGHTSIM_TILE=KxJ` and `LIGHTSIM_CHUNK=N` override
the default. The kernel module that ships has the two tiles the default
picks (128x4 on Vulkan, 64x8 on Metal); the other tiles of the sweep (32x8,
64x4, 128x2, 128x8, 32x32) are in a module built with
`SPIRV_FEATURES=tile-sweep scripts/build_spirv.sh DIR` and loaded with
`LIGHTSIM_SPV=DIR/lightsim_kernels.spv`.

Several devices (`"vulkan:0,1"`) exchange the x halos of their slabs through
the host every half step (wgpu has no copies between devices): each device
gets its queued work together with copies of its boundary planes into a
mapped buffer, and the host waits once per device for them, so the devices
run side by side up to each exchange. On two RTX PRO 6000s (best of two):

| Vacuum box | one card | two cards | two cards, synchronous exchange | CUDA, one card | CUDA, two cards |
|---|---|---|---|---|---|
| 256³ | 24.3 | 27.4 | 12.4 | 24.1 | 37.1 |
| 384³ | 26.0 | 38.0 | 18.7 | 25.8 | 45.1 |
| 512³ | 26.8 | 41.9 | 21.8 | 26.8 | 49.2 |

The synchronous exchange (`LIGHTSIM_ASYNC_HALO=0`, the only one before)
read every plane with a full wait of every device and made two cards slower
than one; the CUDA backend copies the halos between the GPUs directly. Both
give the same values.

On an Apple M1 Pro through Metal (measured while the machine was busy with
other work) the split kernels run the vacuum box of 256³ cells at 1.6 and the
gold sphere at 1.5 billion cell updates per second, the rotated crystal
(192³) at 0.6; the 2-D step runs the 2-D TE box at 4.1 (split: 1.8). The 3-D
fused kernel runs the 256³ box at 1.28 (64 x 8 tiles of 16 planes), level
with or slower than the split kernels on that machine, which is why Metal
runs 3-D grids split. (It used to run at 0.65, and at 0.04 with 128-wide
tiles: wgpu zero-initializes workgroup memory unless told not to, and on
Metal that is one thread per workgroup clearing the fused kernel's staging
planes while the others wait. The kernels write their workgroup memory before
reading it, so the backend turns that off; `LIGHTSIM_ZERO_WG=1` turns it
back on.)

## Build

The backend needs a Vulkan or Metal driver at run time and nothing at build
time (no Vulkan SDK: the loader is opened when a device is requested).

```bash
cargo build --release -p lightsim-cli --features vulkan     # Linux, Windows
cargo build --release -p lightsim-cli --features metal      # macOS
maturin develop --release --features vulkan                # Python package (metal on macOS)
```

`vulkan` and `metal` are the same feature (`wgpu`): either builds the APIs the
platform has. It combines with `--features cuda`. The double-precision build
(`--features f64`) is CPU only.

The wheels the release workflow builds carry the backend: Linux wheels with
`cuda,vulkan`, Windows wheels with `vulkan`, macOS wheels with `metal` (2.2
to 2.5 MB more per wheel). On a
machine without a Vulkan loader or GPU such a wheel runs on the CPU as
before; asking for `"vulkan:0"` or `"metal:0"` there raises an error that
says no such device exists. With a Metal or Vulkan GPU present and no CUDA
GPU, `device="auto"` picks it; a simulation it cannot run (gain media on a
GPU without double precision, more poles than its kernels unroll) then runs
on the CPU, with a note on stderr.

## Rebuilding the kernels

Only needed after editing `kernels/spirv/src`. `scripts/build_spirv.sh`
compiles the two modules with rust-gpu and copies them into
`crates/lightsim-wgpu/spirv/`. It needs the nightly toolchain that rust-gpu
pins (`kernels/spirv/rust-toolchain.toml`, with `rust-src`, `rustc-dev` and
`llvm-tools`; rustup installs it on first use) and a C++ compiler (rust-gpu
builds SPIRV-Tools from source the first time).

Two rules keep the kernels correct on Metal, whose code comes through naga's
translation:

- A buffer may not be bound twice in one kernel when one binding is
  writable (wgpu refuses it); kernels that update one array in place take it
  once.
- Loops whose results are used after the loop are unrolled (`unroll!` in
  `kernels/spirv/src/lib.rs`): naga's Metal output of rust-gpu's loops lost or
  repeated an iteration's value in such loops.
