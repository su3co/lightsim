# Changelog

## Unreleased

- A grid whose field is larger than one buffer of a Vulkan or Metal device
  runs on that device in several slabs, by itself (before, it was refused
  unless the device was named several times, `vulkan:0,0`). An integrated
  GPU that shares the machine's memory can use all of it: 2.1 billion cells
  on a Radeon 8065S.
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
