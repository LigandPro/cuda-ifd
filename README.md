# cuda-ifd

GPU-accelerated drop-in replacement for Schrödinger Induced Fit Docking (`$SCHRODINGER/ifd`), written in C++20 / CUDA and Python. Supports Standard IFD and Extended IFD15 `.inp` workflows, Maestro `.mae`/`.maegz`/`.sdf` I/O, and outputs standard `report.csv` and `<jobname>-out.maegz`.

## Drop-in CLI Usage

`bin/cuda-ifd` (and alias `bin/ifd`) accepts the same command-line flags as `$SCHRODINGER/ifd`, so existing scripts only swap the executable path:

```bash
# Before (Schrödinger CPU)
/mnt/ligandpro/soft/drug_design/schrodinger/ifd \
  ligand_1.inp -NGLIDECPU 1 -NPRIMECPU 1 -SUBHOST localhost -WAIT

# After (CUDA-IFD GPU)
/path/to/cuda-ifd/bin/cuda-ifd \
  ligand_1.inp -NGLIDECPU 1 -NPRIMECPU 1 -SUBHOST localhost -WAIT
```

Batch multiple `.inp` files in a single GPU invocation (avoids repeated startup and Slurm GPU queue wait):

```bash
cuda-ifd -GPU 0 -WAIT ligand_*.inp
```

### Supported Flags

| Flag | Behavior |
| --- | --- |
| `<jobname>.inp [...]` | One or more Schrödinger IFD `.inp` files |
| `-SUBHOST`, `-HOST`, `-NGLIDECPU`, `-NPRIMECPU`, `-WAIT`, `-NOJOBID`, `-OVERWRITE`, `-RESTART`, `-REMOVE_WORKDIR`, `-CLEANUP`, `-NOLOCAL`, `-SAVE`, `-RETRIES` | Accepted natively for 1-to-1 script compatibility |
| `-JOBNAME <name>` | Override `<jobname>-out.maegz` output prefix |
| `-STRICT` | Stop immediately on error in multi-file batch mode |
| `-D`, `-DEBUG` | Print verbose job and stage diagnostics |
| `-v`, `-version` / `-h`, `-help` | Print version or usage |
| `-GPU <id>` / `--gpu <id>` | CUDA GPU index (default `0`, respects `CUDA_VISIBLE_DEVICES`) |
| `-OPLS <ver>` / `--opls <ver>` | Force field version (default from `.inp`; `OPLS4` maps to `OPLS_2005` unless `--strict-opls`) |
| `--out-dir <dir>` | Override output directory (defaults to CWD for single job, `.inp` dir for batch) |

## Benchmarks (Schrödinger CDK2 + Staurosporine Tutorial)

| Protocol / Stage | Schrödinger 2026-2 (8 CPU) | `cuda-ifd` (1× RTX 4090) | Speedup | Accuracy vs Schrödinger |
| --- | --- | --- | --- | --- |
| OPLS energy & forces (2,322 atoms) | `mmffld` CPU | `src/opls_vsgb.cu` | — | `\|dE\| = 4.5e-11 kcal/mol`, `max\|dF\| = 4.8e-12` |
| `PPREP` | 29.9 s | 1.5–1.8 s | ~18× | `heavy_rmsd = 0.076 Å` (limit `0.18 Å`) |
| `TRIM` / `VDW_SCALING` / `PREDICT_FLEX` | 54.5 s | 0.08–0.21 s | >250× | Exact residue selection match |
| Initial Glide SP docking | 94.0 s | 0.57–1.97 s | 48×–164× | Top-1 pose `1.90 Å`, min-of-20 `0.59 Å` |
| Full Standard IFD (`OPLS_2005`) | **894 s** (14.9 min) | **14–20 s** | **45×–64×** | Final pose #1 `0.59–0.68 Å` heavy-atom RMSD |
| Full Extended IFD15 (A–G) | **635 s+** | **31–45 s** | **~15×–30×** | Exact `report.csv` schema & Pose Viewer output |

Against typical 2-CPU Slurm IFD slots (~2–5 h per ligand), a single A100/RTX 4090 GPU delivers ~**100×–300×** wall-clock speedup.

## Build

Requires CMake ≥ 3.24, Ninja, CUDA Toolkit (`nvcc` 12.x/13.x), and a local Schrödinger installation (`$SCHRODINGER`) for Maestro I/O, `mmffld` parameter extraction, and MolProbity rotamers.

```bash
cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
ninja -C build
```

`libcuda_ifd.so` links `libcudart` statically and targets `sm_80` (A100), `sm_89` (RTX 4090), and `sm_90` (H100).

## Architecture

- `src/opls_vsgb.cu` — FP64/FP32 OPLS bonded, 1-4, nonbonded, VSGB 2.1 variable-dielectric OBC2/ACE implicit solvent, and batched L-BFGS.
- `src/sasa_flex.cu` — GPU Shrake-Rupley SASA and pairwise heavy-atom RMSD matrix.
- `src/glide_grid_dock.cu` — 6-channel 3D receptor grids, cavity site-point detection, Hopf SO(3) pose search, torsion refinement, exact-atom polish, and Glide-SP scoring.
- `src/prime_refine.cu` — Batched GPU `SIDE_PRED` (MolProbity rotamers) and GPU-resident monotonic `SITE_OPT` / `PPREP` minimizer.
- `cuda_ifd/` — `.inp` parser, `mmffld` extractor, stage orchestrator, and Schrödinger-compatible CLI.

## Known Limitations

- **Force field (`OPLS4` → `OPLS_2005`)**: Schrödinger's `mmffld` redacts `OPLS4` (`F16`) numerical constants without a developer license. Requests for `OPLS4` automatically fall back to `OPLS_2005` (`F14`) with a warning (pass `--strict-opls` to fail instead).
- **`Prime_Energy` offset**: Analytical OPLS + VSGB 2.1 differs by ~6–7% in absolute `r_psp_Prime_Energy` from closed-source `plop` (which adds proprietary `SelfCont`/`PACKING` terms), while reproducing binding poses within 0.55–0.68 Å RMSD.
- **Scope**: Covalent IFD, membrane mode (`USE_MEMBRANE yes`), and Glide positional/H-bond/core constraint files are not yet implemented.
