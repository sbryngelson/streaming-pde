# streaming-pde

[![arXiv](https://img.shields.io/badge/arXiv-2612.10012-b31b1b.svg)](https://arxiv.org/abs/2612.10012)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![C11](https://img.shields.io/badge/C11-HIP-555555.svg)
![ROCm](https://img.shields.io/badge/ROCm-MI300A-ed1c24.svg)
![MPI](https://img.shields.io/badge/MPI-GPU--aware-6a5acd.svg)

PDE solver state on near-node flash, streamed through GPU memory. Code for:

> S. H. Bryngelson, *Beyond GPU memory at in-core speed: streaming PDE solvers from near-node flash*, [arXiv:2612.10012](https://arxiv.org/abs/2612.10012) (2026).

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/concept-dark.svg">
  <img src="assets/concept-light.svg" alt="(a) a chassis of 16 nodes shares one Rabbit; (b) each GPU streams blocks of the state through its memory; (c) each block is advanced tau steps per read" width="100%">
</picture></p>

Read a block from flash once, advance it many steps (skewed tiles), write it back. I/O overlaps compute.
LLNL Tuolumne (MI300A): 21.8x in-core capacity at 96% in-core speed (fp32), 100x at 94% (zfp). 1-256 nodes: 82-89%.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/positioning-dark.svg">
  <img src="assets/positioning-light.svg" alt="Fraction of in-core speed against oversubscription, prior out-of-core work and this work" width="100%">
</picture></p>

## Build

Needs: ROCm, ROCm-aware MPI, libnuma, gcc 12+ or clang, CMake.

```bash
third_party/get_zfp.sh   # zfp 1.0.1
make                     # bin/sigr-gpu-mpi32: compressible flow (IGR)
make wave                # bin/sigr-wave-mpi32: acoustic wave equation
make cpu                 # bin/sigr-cpu: host only, no GPU or MPI
```

Defaults target El Capitan-class machines. Override `ROCM`, `ARCH`, `MPI_ROCM`, `GTL` on the `make` line.

## Run

CPU, small:

```bash
./bin/sigr-cpu --nx 64 --nz 256 --case tgv --dt 1e-3 --codec none --store-prec 64 --nwarm 0 --sigma-burnin 0 \
    --sigma-warm 0 --njac 2 --njac-warm 2 --tsteps 1 --sweeps 4 --stream --hbm-mib 900 --path /tmp/state.bin
```

Paper run, in a Flux allocation with a Rabbit (1 node, 5.4x, zfp):

```bash
NZ=34816 TS=64 STORAGE=zfp bash run/stream.sh
```

- `run/paper.sh`: the paper's main runs
- `python3 bench/costmodel.py`: cost model vs measured runs
- `python3 bench/projection.py`: projection to all of El Capitan

## License

Apache 2.0, see `LICENSE`. `src/gpu_zfp.hip` derives from zfp (BSD 3-Clause, LLNS); notice in that file.
