# cuda-ifd

GPU-accelerated drop-in replacement for Schrödinger Induced Fit Docking (`$SCHRODINGER/ifd`), written in C++20 / CUDA and Python. Supports Standard IFD, Extended IFD15, pluggable Matcha / Hybrid ML pose generation, Glide constraints (core/H-bond/positional), implicit membrane (`USE_MEMBRANE yes`), Covalent IFD, and exact official Schrödinger `OPLS4` scoring.

## Drop-in CLI Usage

`bin/cuda-ifd` (and alias `bin/ifd`) accepts the same flags as `$SCHRODINGER/ifd`:

```bash
# Before (Schrödinger CPU)
/mnt/ligandpro/soft/drug_design/schrodinger/ifd \
  ligand_1.inp -NGLIDECPU 1 -NPRIMECPU 1 -SUBHOST localhost -WAIT

# After (CUDA-IFD GPU — auto-uses exact OPLS4 scoring when .inp requests OPLS4)
/mnt/ligandpro/soft/drug_design/cuda-ifd/bin/cuda-ifd \
  ligand_1.inp -NGLIDECPU 8 -NPRIMECPU 8 -SUBHOST localhost -WAIT

# Pure-GPU fastest mode (OPLS_2005, ~14-20 s/ligand)
/mnt/ligandpro/soft/drug_design/cuda-ifd/bin/cuda-ifd --fast -GPU 0 ligand_*.inp

# Matcha ML pose generator + GPU flexible pocket refinement + exact OPLS4 scoring
/mnt/ligandpro/soft/drug_design/cuda-ifd/bin/cuda-ifd --matcha ligand_1.inp -NGLIDECPU 8 -NPRIMECPU 8

# Hybrid mode (Matcha + GPU 3D-grid pose pools merged & RMSD-deduplicated before GPU flexible refinement)
/mnt/ligandpro/soft/drug_design/cuda-ifd/bin/cuda-ifd --hybrid ligand_*.inp -NGLIDECPU 8 -NPRIMECPU 8
```

### Pose Generation Engines (`--dock-engine`)

- `grid` (default): classic GPU 3D-grid search (65,536 poses + torsion refinement) on softened/trimmed pocket.
- `matcha` (`--matcha`): runs Matcha 3-stage Riemannian flow matching in an isolated PyTorch/CUDA subprocess (auto-detects `/mnt/ligandpro/soft/drug_design/matcha`) on the intact prepared receptor with persistent disk caching of ESM-2 receptor embeddings, maps heavy-atom coordinates back onto the exact prepared Maestro ligand topology (preserving formal charges, protonation, and local-frame hydrogens), applies an IFD-adapted relaxed clash filter (strict intramolecular geometry, allowing minor side-chain clashes to be resolved by GPU `PRIME_REFINEMENT`), and releases GPU memory before flexible pocket refinement. Multi-ligand `.inp` files and multi-`.inp` CLI batches sharing a target receptor are automatically batched into a single Matcha invocation.
- `hybrid` (`--hybrid`): merges Matcha and GPU grid pose pools with heavy-atom RMSD deduplication (`--hybrid-rmsd-dedup 0.75`, `--hybrid-matcha-fraction 0.5`) before GPU `PRIME_REFINEMENT`, tagging each final complex with `s_ifd_pose_source` (`matcha` / `grid`) and `r_matcha_error_estimate`.

### Scoring Modes

- `--scoring-mode auto` (default): GPU runs conformational search, `SIDE_PRED`, and `SITE_OPT`; when `.inp` requests `OPLS4`/`OPLS3e`, official licensed `$SCHRODINGER/prime` (`PRIME_TYPE ENERGY`) and `$SCHRODINGER/glide` (`mininplace`) compute exact `OPLS4` `r_psp_Prime_Energy` (verified to `1.7e-5 kcal/mol`) and `r_i_glide_gscore` in parallel across `-NPRIMECPU`/`-NGLIDECPU` workers.
- `--scoring-mode exact` (`--exact-opls4`): always evaluates final scores via official Schrödinger binaries.
- `--scoring-mode gpu` (`--fast`): 100% GPU `OPLS_2005` + VSGB 2.1 (~14–20 s/ligand, ~45×–300× speedup).

### Supported Features & Flags

| Category | Supported Directives / Flags |
| --- | --- |
| Native IFD CLI | `-SUBHOST`, `-HOST`, `-NGLIDECPU`, `-NPRIMECPU`, `-JOBNAME`, `-WAIT`, `-NOJOBID`, `-OVERWRITE`, `-RESTART`, `-REMOVE_WORKDIR`, `-CLEANUP`, `-NOLOCAL`, `-SAVE`, `-STRICT`, `-RETRIES`, `-D/-DEBUG`, `-v/-version`, `-h/-help` |
| GPU Extensions | `-GPU/--gpu`, `-OPLS/--opls`, `--scoring-mode auto\|exact\|gpu`, `--exact-opls4`, `--fast`, `--out-dir`, multi-`.inp` batching |
| Matcha / Hybrid | `--dock-engine grid\|matcha\|hybrid`, `--matcha`, `--hybrid`, `--matcha-dir`, `--matcha-checkpoints`, `--matcha-samples`, `--matcha-clash-policy relaxed\|strict\|none`, `--matcha-blind`, `--matcha-cache-dir`, `--hybrid-rmsd-dedup`, `--hybrid-matcha-fraction`, `.inp`: `DOCKING_ENGINE`, `MATCHA_SAMPLES`, `MATCHA_CLASH_POLICY`, `MATCHA_BLIND` |
| Constraints | `GRIDGEN_CONSTRAINT_FILE` / `CONSTRAINT_FILE` (`.con` & JSON), `DOCKING_USE_CONS`, `DOCKING_NREQUIRED_CONS`, `HBOND_CONSTRAINTS`, `POS_CONSTRAINTS`, `DOCKING_CORE_RESTRAIN`, `DOCKING_CORE_SMARTS`, `DOCKING_CORE_ATOMS`, `DOCKING_CORE_POS_MAX_RMSD`, `REF_LIGAND_FILE` |
| Implicit Membrane | `USE_MEMBRANE yes`, `MEMBRANE_FILE`, `MEMBRANE_THICKNESS`, `MEMBRANE_CENTER_Z`, Maestro `r_psp_Membrane_z_min/z_max` |
| Covalent IFD | `STAGE COVALENT_DOCKING` / `COVALENT yes`, `COVALENT_RESIDUE`, `COVALENT_RECEPTOR_ATOM`, `COVALENT_LIGAND_ATOM`, `REACTION_SMARTS`, `COVALENT_BOND_LENGTH`, `r_cdock_affinity` |

## Benchmarks (Schrödinger CDK2 + Staurosporine Tutorial)

| Mode | Schrödinger 2026-2 | `cuda-ifd` (1× RTX 4090) | Speedup | Accuracy |
| --- | --- | --- | --- | --- |
| Pure GPU (`OPLS_2005`, `--fast`) | 894 s (8 CPU) / ~2–5 h (2 CPU Slurm) | **14–20 s** | **45×–64×** (vs 8 CPU) / **100×–300×** (vs 2 CPU) | OPLS `4.5e-11 kcal/mol`; pose #1 `0.55–0.68 Å` RMSD |
| Exact `OPLS4` Hybrid (`--scoring-mode auto/exact`) | 1,097 s (8 CPU) / ~2–5 h (2 CPU Slurm) | **~45–75 s** (1 GPU + 8 CPU) | **~15×–25×** (vs 8 CPU) / **60×–180×** (vs 2 CPU) | Exact official `OPLS4` `Prime_Energy` (`1.7e-5 kcal/mol`) & `GlideScore` |
| Extended IFD15 (A–G, `--fast`) | 635 s+ (8 CPU) | **31–45 s** | **~15×–30×** | Exact `report.csv` schema & Maestro Pose Viewer |

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
ninja -C build
```

`libcuda_ifd.so` links `libcudart` statically and targets `sm_80` (A100), `sm_89` (RTX 4090), and `sm_90` (H100).
