"""Drop-in Schrodinger IFD-compatible CLI for CUDA-IFD."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__version__ = "0.7.0"

USAGE_TEXT = """Usage: cuda-ifd [options] <jobname>.inp [<jobname2>.inp ...]

Drop-in GPU-accelerated replacement for $SCHRODINGER/ifd.

Schrodinger IFD Compatible Options:
  -v, -version            Show version and exit.
  -h, -help               Show this help message and exit.
  -SUBHOST <host>         Accepted for compatibility (runs on local GPU).
  -HOST <hostname>        Accepted for compatibility (runs on local GPU).
  -NGLIDECPU <N>          Parallel CPU workers for exact Glide OPLS4 rescoring.
  -NPRIMECPU <N>          Parallel CPU workers for exact Prime OPLS4 rescoring.
  -JOBNAME <name>         Override output jobname (<jobname>-out.maegz).
  -REMOVE_WORKDIR         Accepted for compatibility.
  -CLEANUP                Accepted for compatibility.
  -OVERWRITE              Overwrite existing outputs (default).
  -NOLOCAL                Accepted for compatibility.
  -WAIT                   Run synchronously until completion (default).
  -SAVE                   Accepted for compatibility.
  -NOJOBID                Run directly without Job Control (default).
  -STRICT                 Stop immediately if any job fails in batch mode.
  -RETRIES <N>            Accepted for compatibility.
  -RESTART                Accepted for compatibility.
  -D, -DEBUG              Print verbose diagnostics and stage timings.

CUDA-IFD Extensions:
  -GPU, --gpu <id>        CUDA device index (default: 0, respects CUDA_VISIBLE_DEVICES).
  -OPLS, --opls <ver>     Force OPLS version (default: from .inp).
  --scoring-mode <mode>   auto | exact | gpu (default: auto).
                          auto  = official Schrodinger OPLS4 scoring when .inp requests OPLS4,
                                  pure GPU for OPLS_2005.
                          exact = always score via official Schrodinger prime ENERGY + glide mininplace.
                          gpu   = 100% GPU OPLS_2005 fastest mode (~14-20 s/ligand).
  --exact-opls4           Alias for --scoring-mode exact.
  --fast                  Alias for --scoring-mode gpu.
  --strict-opls           Fail instead of mapping OPLS4/F16 to OPLS_2005 in gpu mode.
  -OUT_DIR, --out-dir <d> Output directory (default: CWD for single job, .inp dir for batch).

ML & External Stage-1 Pose Engines:
  --dock-engine <mode>    grid | glide | matcha | hybrid | matcha564k | balmus |
                          sigmatcha | sigmatcha484k | external (default: grid).
                          grid   = classic GPU 3D-grid conformational search (65k poses).
                          glide  = official Schrodinger Glide SP softened initial docking.
                          matcha = Matcha 2.0.0 + GNINA scoring/minimization on intact receptor
                                   followed by GPU flexible pocket refinement.
                          hybrid = merges Matcha 2.0.0 + GNINA and GPU grid pose pools
                                   before GPU flexible pocket refinement.
                          matcha564k = New Matcha ch-564000 constrained docking.
                          balmus = BALMUS two-level pocket-fragment EMA + GNINA.
                          sigmatcha = SigMatcha / FragMatcha 330k EMA + gnina_fast.
                          sigmatcha484k = SigMatcha no-leak EMA (484k / MOAD+CCD).
                          external = load pre-ranked poses from --external-poses <sdf|dir>.
  --matcha                Shorthand for --dock-engine matcha.
  --hybrid                Shorthand for --dock-engine hybrid.
  --matcha564k            Shorthand for --dock-engine matcha564k.
  --balmus                Shorthand for --dock-engine balmus.
  --sigmatcha             Shorthand for --dock-engine sigmatcha.
  --sigmatcha484k         Shorthand for --dock-engine sigmatcha484k.
  --glide                 Shorthand for --dock-engine glide (Schrodinger Glide Stage 1).
  --external-poses <path> Multi-pose SDF file or directory of SDFs (selects external engine).
  --stage3-mode <mode>    mininplace | redock (default: mininplace).

Configurable Stage-2 Flexible Pocket Refinement:
  --refine-engine <mode>  cuda | prime | none (default: cuda).
                          cuda  = GPU MolProbity SIDE_PRED + union SITE_OPT (~10-15 s).
                          prime = official Schrodinger CPU Prime SIDE_PRED + SITE_OPT.
                          none  = skip receptor relaxation (rigid pocket scoring).
  --refine-distance <A>   Override flexible side-chain shell radius in Angstroms (default: .inp / 5.0).
  --refine-backbone       Also minimize backbone atoms inside the refinement shell.
  --refine-passes <N>     Override number of Stage-2 refinement passes (default: .inp / 1).
  --matcha-dir <path>     Matcha installation root (auto-detects /mnt/ligandpro/soft/drug_design/matcha).
  --matcha-samples <N>    Poses sampled per ligand by Matcha / ML engines (default: 20).
  --matcha-blind          Run blind whole-protein docking in Matcha (ignore box center).
  --matcha-scorer <mode>  gnina_fast | gnina | none (default: gnina_fast; score-only without minimize).
  --matcha-minimize       Enable GNINA L-BFGS minimization during Stage-1 Matcha scoring.
  --matcha-no-minimize    Disable GNINA L-BFGS minimization during Stage-1 Matcha scoring (default).
  --matcha-no-gnina       Skip GNINA Stage-1 scoring completely (alias for --matcha-scorer none).
  --matcha-filters        Run PoseBusters fast-filter pass on Stage-1 Matcha poses.
  --matcha-skip-filters   Skip PoseBusters fast-filter pass on Stage-1 Matcha poses (default).
  --matcha-gnina-workers <N> Concurrent GNINA workers during Stage-1 scoring (default: 8).
  --engine-repo <path>    Override source repository path for new ML Stage-1 engines.
  --engine-checkpoint <p> Override checkpoint path for new ML Stage-1 engines.
  --engine-config <path>  Override config / secondary checkpoint path for ML Stage-1 engines.
  --engine-python <path>  Override Python interpreter for ML Stage-1 engines.
  --engine-cache <path>   Override cache directory for ML Stage-1 engines.
"""


@dataclass
class CLIArgs:
    inp_files: list[str] = field(default_factory=list)
    out_dir: str | None = None
    gpu: int = 0
    opls: str | None = None
    scoring_mode: str = "auto"
    strict_opls: bool = False
    dock_engine: str | None = None
    matcha_dir: str | None = None
    matcha_samples: int | None = None
    matcha_blind: bool = False
    matcha_scorer: str | None = None
    matcha_gnina_workers: int | None = None
    matcha_filters: bool | None = None
    external_poses: str | None = None
    engine_repo: str | None = None
    engine_checkpoint: str | None = None
    engine_config: str | None = None
    engine_python: str | None = None
    engine_cache: str | None = None
    stage3_mode: str = "mininplace"
    refine_engine: str = "cuda"
    refine_distance: float | None = None
    refine_backbone: bool | None = None
    refine_passes: int | None = None
    jobname: str | None = None
    n_glide_cpus: int | None = None
    n_prime_cpus: int | None = None
    strict: bool = False
    debug: bool = False
    show_help: bool = False
    show_version: bool = False
    compat_flags: dict[str, str | bool] = field(default_factory=dict)


def parse_schrodinger_args(argv: list[str]) -> CLIArgs:
    res = CLIArgs()
    if os.environ.get("CUDA_IFD_GPU", "").isdigit():
        res.gpu = int(os.environ["CUDA_IFD_GPU"])

    value_flags = {
        "-subhost", "--subhost",
        "-host", "--host",
        "-nglidecpu", "--nglidecpu",
        "-nprimecpu", "--nprimecpu",
        "-retries", "--retries",
        "-jobname", "--jobname",
        "-gpu", "--gpu",
        "-opls", "--opls",
        "-scoring_mode", "--scoring-mode", "--scoring_mode",
        "-out_dir", "--out-dir", "--out_dir",
        "-dock_engine", "--dock-engine", "--dock_engine", "--engine",
        "--matcha-dir", "--matcha_dir",
        "--matcha-samples", "--matcha_samples",
        "--matcha-scorer", "--matcha_scorer",
        "--matcha-gnina-workers", "--matcha_gnina_workers",
        "--external-poses", "--external_poses", "-external_poses",
        "--stage3-mode", "--stage3_mode",
        "--refine-engine", "--refine_engine",
        "--refine-distance", "--refine_distance",
        "--refine-passes", "--refine_passes",
        "--engine-repo", "--engine_repo",
        "--engine-checkpoint", "--engine_checkpoint",
        "--engine-config", "--engine_config",
        "--engine-python", "--engine_python",
        "--engine-cache", "--engine_cache",
    }
    bool_flags = {
        "-remove_workdir", "--remove-workdir",
        "-cleanup", "--cleanup",
        "-overwrite", "--overwrite",
        "-nolocal", "--nolocal",
        "-wait", "--wait",
        "-save", "--save",
        "-nojobid", "--nojobid",
        "-strict", "--strict",
        "-restart", "--restart",
        "-d", "-dd", "-debug", "--debug",
        "--strict-opls",
        "-exact_opls4", "--exact-opls4",
        "-fast", "--fast",
        "-matcha", "--matcha",
        "-hybrid", "--hybrid",
        "-matcha564k", "--matcha564k",
        "-balmus", "--balmus",
        "-sigmatcha", "--sigmatcha",
        "-sigmatcha484k", "--sigmatcha484k",
        "-glide", "--glide", "--glide-stage1",
        "--refine-backbone", "--refine_backbone",
        "--matcha-blind", "--matcha_blind",
        "--matcha-minimize", "--matcha_minimize",
        "--matcha-no-minimize", "--matcha_no_minimize",
        "--matcha-no-gnina", "--matcha_no_gnina",
        "--matcha-filters", "--matcha_filters",
        "--matcha-skip-filters", "--matcha_skip_filters",
    }

    i = 0
    while i < len(argv):
        tok = argv[i]
        eq_val = None
        if "=" in tok and tok.startswith("-"):
            tok, eq_val = tok.split("=", 1)
        low = tok.lower()

        if low in ("-h", "-help", "--help"):
            res.show_help = True
            i += 1
            continue
        if low in ("-v", "-version", "--version"):
            res.show_version = True
            i += 1
            continue

        if low in value_flags:
            if eq_val is not None:
                val = eq_val
                i += 1
            else:
                if i + 1 >= len(argv):
                    raise SystemExit(f"cuda-ifd: option {tok} requires a value")
                val = argv[i + 1]
                i += 2
            if low in ("-gpu", "--gpu"):
                res.gpu = int(val)
            elif low in ("-opls", "--opls"):
                res.opls = val
            elif low in ("-scoring_mode", "--scoring-mode", "--scoring_mode"):
                if val.lower() not in ("auto", "exact", "gpu"):
                    raise SystemExit(f"cuda-ifd: invalid --scoring-mode {val!r} (expected auto|exact|gpu)")
                res.scoring_mode = val.lower()
            elif low in ("-dock_engine", "--dock-engine", "--dock_engine", "--engine"):
                valid_engines = ("grid", "glide", "matcha", "hybrid", "matcha564k", "balmus", "sigmatcha", "sigmatcha484k", "external")
                if val.lower() not in valid_engines:
                    raise SystemExit(f"cuda-ifd: invalid --dock-engine {val!r} (expected {'|'.join(valid_engines)})")
                res.dock_engine = val.lower()
            elif low in ("--matcha-dir", "--matcha_dir"):
                res.matcha_dir = val
            elif low in ("--matcha-samples", "--matcha_samples"):
                res.matcha_samples = max(1, int(val))
            elif low in ("--matcha-scorer", "--matcha_scorer"):
                if val.lower() not in ("gnina_fast", "gnina", "none"):
                    raise SystemExit(f"cuda-ifd: invalid --matcha-scorer {val!r} (expected gnina_fast|gnina|none)")
                res.matcha_scorer = val.lower()
            elif low in ("--matcha-gnina-workers", "--matcha_gnina_workers"):
                res.matcha_gnina_workers = max(1, int(val))
            elif low in ("--external-poses", "--external_poses", "-external_poses"):
                res.external_poses = val
                if res.dock_engine is None:
                    res.dock_engine = "external"
            elif low in ("--stage3-mode", "--stage3_mode"):
                if val.lower() not in ("mininplace", "redock"):
                    raise SystemExit(f"cuda-ifd: invalid --stage3-mode {val!r} (expected mininplace|redock)")
                res.stage3_mode = val.lower()
            elif low in ("--refine-engine", "--refine_engine"):
                if val.lower() not in ("cuda", "prime", "none"):
                    raise SystemExit(f"cuda-ifd: invalid --refine-engine {val!r} (expected cuda|prime|none)")
                res.refine_engine = val.lower()
            elif low in ("--refine-distance", "--refine_distance"):
                dist_v = float(val)
                if dist_v <= 0.0:
                    raise SystemExit(f"cuda-ifd: --refine-distance must be > 0, got {val!r}")
                res.refine_distance = dist_v
            elif low in ("--refine-passes", "--refine_passes"):
                res.refine_passes = max(1, int(val))
            elif low in ("--engine-repo", "--engine_repo"):
                res.engine_repo = val
            elif low in ("--engine-checkpoint", "--engine_checkpoint"):
                res.engine_checkpoint = val
            elif low in ("--engine-config", "--engine_config"):
                res.engine_config = val
            elif low in ("--engine-python", "--engine_python"):
                res.engine_python = val
            elif low in ("--engine-cache", "--engine_cache"):
                res.engine_cache = val
            elif low in ("-out_dir", "--out-dir", "--out_dir"):
                res.out_dir = val
            elif low in ("-jobname", "--jobname"):
                res.jobname = val
            elif low in ("-nglidecpu", "--nglidecpu"):
                res.n_glide_cpus = int(val)
                res.compat_flags["nglidecpu"] = val
            elif low in ("-nprimecpu", "--nprimecpu"):
                res.n_prime_cpus = int(val)
                res.compat_flags["nprimecpu"] = val
            else:
                res.compat_flags[low.lstrip("-")] = val
            continue

        if low in bool_flags:
            if low in ("-d", "-dd", "-debug", "--debug"):
                res.debug = True
            elif low in ("-strict", "--strict"):
                res.strict = True
            elif low == "--strict-opls":
                res.strict_opls = True
            elif low in ("-exact_opls4", "--exact-opls4"):
                res.scoring_mode = "exact"
            elif low in ("-fast", "--fast"):
                res.scoring_mode = "gpu"
            elif low in ("-matcha", "--matcha"):
                res.dock_engine = "matcha"
            elif low in ("-hybrid", "--hybrid"):
                res.dock_engine = "hybrid"
            elif low in ("-matcha564k", "--matcha564k"):
                res.dock_engine = "matcha564k"
            elif low in ("-balmus", "--balmus"):
                res.dock_engine = "balmus"
            elif low in ("-sigmatcha", "--sigmatcha"):
                res.dock_engine = "sigmatcha"
            elif low in ("-sigmatcha484k", "--sigmatcha484k"):
                res.dock_engine = "sigmatcha484k"
            elif low in ("-glide", "--glide", "--glide-stage1"):
                res.dock_engine = "glide"
            elif low in ("--refine-backbone", "--refine_backbone"):
                res.refine_backbone = True
            elif low in ("--matcha-blind", "--matcha_blind"):
                res.matcha_blind = True
            elif low in ("--matcha-minimize", "--matcha_minimize"):
                res.matcha_scorer = "gnina"
            elif low in ("--matcha-no-minimize", "--matcha_no_minimize"):
                res.matcha_scorer = "gnina_fast"
            elif low in ("--matcha-no-gnina", "--matcha_no_gnina"):
                res.matcha_scorer = "none"
            elif low in ("--matcha-filters", "--matcha_filters"):
                res.matcha_filters = True
            elif low in ("--matcha-skip-filters", "--matcha_skip_filters"):
                res.matcha_filters = False
            else:
                res.compat_flags[low.lstrip("-")] = True
            i += 1
            continue

        if tok.startswith("-"):
            raise SystemExit(f"cuda-ifd: unrecognized option: {tok}\nRun cuda-ifd -help for usage.")

        res.inp_files.append(tok)
        i += 1

    return res


def build_matcha_config(args: CLIArgs):
    from cuda_ifd.stages.matcha_engine import MatchaConfig

    return MatchaConfig(
        engine=args.dock_engine,
        matcha_dir=args.matcha_dir,
        n_samples=args.matcha_samples,
        blind=True if args.matcha_blind else None,
        scorer=args.matcha_scorer,
        gnina_workers=args.matcha_gnina_workers,
        run_filters=args.matcha_filters,
        external_poses=args.external_poses,
        engine_repo=args.engine_repo,
        engine_checkpoint=args.engine_checkpoint,
        engine_config=args.engine_config,
        engine_python=args.engine_python,
        engine_cache=args.engine_cache,
        stage3_mode=args.stage3_mode,
    )


def _prebatch_matcha_across_inps(inp_paths: list[str], args: CLIArgs, matcha_cfg):
    """Batch Matcha / SigMatcha inference once across multiple .inp files (single or multi-receptor)."""
    from schrodinger import structure
    from cuda_ifd.inp_parser import parse_ifd_inp
    from cuda_ifd.stages.flex_trim import get_apo_receptor, parse_binding_site_coords
    from cuda_ifd.stages.matcha_engine import parse_matcha_config_from_spec, run_matcha_multi_receptor_batch
    from cuda_ifd.stages.ml_engines import run_ml_multi_receptor_batch
    from cuda_ifd.stages.pipeline import _resolve_path, _select_ligands
    from cuda_ifd.stages.pprep import run_pprep_stage

    batchable_engines = ("matcha", "hybrid", "sigmatcha", "sigmatcha484k")
    groups: dict[tuple, list[dict]] = {}
    for inp in inp_paths:
        p = Path(inp)
        if not p.exists():
            continue
        try:
            spec = parse_ifd_inp(str(p))
            eff_cfg = parse_matcha_config_from_spec(spec, matcha_cfg)
            if eff_cfg.engine not in batchable_engines or not spec.input_files:
                continue
            rec_path = _resolve_path(spec.base_dir, spec.input_files[0]).resolve()
            pprep_rmsd = None
            first_bs = None
            lig_file = None
            ligs_to_dock = "all"
            initial_n_poses = 20
            for stg in spec.stages:
                if stg.kind == "PPREP":
                    pprep_rmsd = float(stg.params.get("RMSD", "0.18"))
                if "BINDING_SITE" in stg.params and first_bs is None:
                    first_bs = stg.params["BINDING_SITE"]
                if "LIGAND_FILE" in stg.params and lig_file is None:
                    lig_file = _resolve_path(spec.base_dir, stg.params["LIGAND_FILE"]).resolve()
                    ligs_to_dock = stg.params.get("LIGANDS_TO_DOCK", "all")
                if stg.kind == "INITIAL_DOCKING":
                    initial_n_poses = 20
                elif stg.kind in ("GLIDE_DOCKING2", "COVALENT_DOCKING", "COVDOCK") and initial_n_poses == 20:
                    initial_n_poses = int(stg.params.get("DOCKING_POSES_PER_LIG", "20"))
            if lig_file is None or not lig_file.exists() or not rec_path.exists():
                continue
            first_bs = first_bs or "ligand :400"
            eng_group = "matcha" if eff_cfg.engine in ("matcha", "hybrid") else eff_cfg.engine
            gkey = (eng_group, eff_cfg.blind, eff_cfg.n_samples, eff_cfg.scorer, eff_cfg.run_filters)
            groups.setdefault(gkey, []).append(
                {
                    "inp_key": str(p.resolve()),
                    "rec_path": rec_path,
                    "pprep_rmsd": pprep_rmsd,
                    "binding_site": first_bs,
                    "lig_file": lig_file,
                    "ligs_to_dock": ligs_to_dock,
                    "max_poses": max(initial_n_poses, eff_cfg.n_samples),
                    "cfg": eff_cfg,
                }
            )
        except Exception:
            continue

    precomputed_by_inp: dict[str, dict[int, tuple[list[dict], dict]]] = {}
    for gkey, items in groups.items():
        if len(items) < 2:
            continue
        ref = items[0]
        eng_group = gkey[0]
        rec_cache: dict[tuple[str, float | None, str], tuple[Any, Any]] = {}

        batch_items = []
        uid_lookup: dict[str, tuple[str, int]] = {}
        max_p = 20
        for j_idx, it in enumerate(items):
            rkey = (str(it["rec_path"]), it["pprep_rmsd"], it["binding_site"])
            if rkey not in rec_cache:
                rec_st = structure.StructureReader.read(str(it["rec_path"]))
                if it["pprep_rmsd"] is not None:
                    rec_st, _ = run_pprep_stage(rec_st, rmsd_limit=it["pprep_rmsd"], device_id=args.gpu)
                try:
                    apo_complete = get_apo_receptor(rec_st, it["binding_site"])
                except Exception:
                    apo_complete = rec_st.copy()
                box_center = None
                if not it["cfg"].blind:
                    try:
                        site_xyz, _ = parse_binding_site_coords(rec_st, it["binding_site"])
                        if site_xyz is not None and len(site_xyz) > 0:
                            box_center = site_xyz.mean(axis=0)
                    except Exception:
                        box_center = None
                rec_cache[rkey] = (apo_complete, box_center)
            apo_complete, box_center = rec_cache[rkey]
            ligs = _select_ligands(it["lig_file"], it["ligs_to_dock"])
            for l_idx, l_st in enumerate(ligs):
                uid = f"j{j_idx:04d}_l{l_idx:04d}"
                uid_lookup[uid] = (it["inp_key"], l_idx)
                max_p = max(max_p, it["max_poses"])
                batch_items.append(
                    {
                        "uid": uid,
                        "receptor_st": apo_complete,
                        "receptor_key": f"{it['rec_path']}|{it['pprep_rmsd']}|{it['binding_site']}",
                        "lig_st": l_st,
                        "box_center": box_center,
                        "max_poses": it["max_poses"],
                    }
                )
        if not batch_items:
            continue
        n_recs = len(rec_cache)
        print(
            f"[cuda-ifd] Warm {eng_group} batch: {len(items)} .inp jobs, "
            f"{len(batch_items)} ligand(s), {n_recs} receptor(s), samples={ref['cfg'].n_samples}"
        )
        if eng_group == "matcha":
            m_res, m_meta = run_matcha_multi_receptor_batch(
                batch_items,
                ref["cfg"],
                device_id=args.gpu,
                max_poses_per_lig=max_p,
                debug=args.debug,
            )
            print(
                f"[cuda-ifd] Matcha batch done in {m_meta['wall_time_s']:.2f} s "
                f"(esm_cache={'hit' if m_meta['esm_cache_hit'] else 'miss'}, "
                f"inf={m_meta['inference_time_s']:.2f} s, gnina={m_meta['gnina_time_s']:.2f} s, "
                f"scorer={m_meta['scorer']})"
            )
        else:
            m_res, m_meta = run_ml_multi_receptor_batch(
                eng_group,
                batch_items,
                ref["cfg"],
                device_id=args.gpu,
                max_poses_per_lig=max_p,
                debug=args.debug,
            )
            print(
                f"[cuda-ifd] {eng_group} batch done in {m_meta['wall_time_s']:.2f} s "
                f"({len(batch_items)} ligand(s), {n_recs} receptor(s))"
            )
        for uid, (inp_key, l_idx) in uid_lookup.items():
            if uid in m_res:
                precomputed_by_inp.setdefault(inp_key, {})[l_idx] = m_res[uid]

    return precomputed_by_inp


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parse_schrodinger_args(raw_argv)

    if args.show_help:
        print(USAGE_TEXT.strip())
        return 0
    if args.show_version:
        print(f"cuda-ifd {__version__} (Schrodinger IFD-compatible GPU engine)")
        return 0
    if not args.inp_files:
        print(USAGE_TEXT.strip(), file=sys.stderr)
        return 2

    from cuda_ifd.stages.pipeline import run_ifd_pipeline

    matcha_cfg = build_matcha_config(args)
    precomputed_by_inp = (
        _prebatch_matcha_across_inps(args.inp_files, args, matcha_cfg)
        if len(args.inp_files) > 1
        else {}
    )

    failures = 0
    multi = len(args.inp_files) > 1
    for idx, inp in enumerate(args.inp_files, 1):
        inp_p = Path(inp)
        if not inp_p.exists():
            print(f"[cuda-ifd] ERROR: input file not found: {inp}", file=sys.stderr)
            failures += 1
            if args.strict:
                return 1
            continue

        if args.out_dir:
            job_out = args.out_dir
        elif multi:
            job_out = str(inp_p.resolve().parent)
        else:
            job_out = str(Path.cwd())

        jobname = args.jobname if (args.jobname and not multi) else inp_p.stem
        if args.debug or multi:
            print(
                f"[cuda-ifd] ({idx}/{len(args.inp_files)}) Running {inp_p} -> {job_out}/{jobname}-out.maegz "
                f"(gpu={args.gpu}, engine={args.dock_engine or 'auto'}, scoring={args.scoring_mode})"
            )

        try:
            res = run_ifd_pipeline(
                str(inp_p),
                out_dir=job_out,
                device_id=args.gpu,
                opls_override=args.opls,
                jobname_override=jobname,
                strict_opls=args.strict_opls,
                scoring_mode=args.scoring_mode,
                n_prime_cpus=args.n_prime_cpus,
                n_glide_cpus=args.n_glide_cpus,
                matcha_config=matcha_cfg,
                precomputed_matcha_poses=precomputed_by_inp.get(str(inp_p.resolve())),
                stage3_mode=args.stage3_mode,
                refine_engine=args.refine_engine,
                refine_distance=args.refine_distance,
                refine_backbone=args.refine_backbone,
                refine_passes=args.refine_passes,
                debug=args.debug,
            )
        except Exception as exc:
            print(f"[cuda-ifd] ERROR on {inp_p}: {exc}", file=sys.stderr)
            failures += 1
            if args.strict or not multi:
                raise
            continue

        print(f"\n=== CUDA-IFD Completed: {res['jobname']} in {res['total_time_s']:.2f} s ===")
        for name, dt, detail in res["stage_timings"]:
            print(f"  {name:24s} {dt:7.3f} s   {detail}")
        print(f"\nTop 5 poses (out_dir={res['out_dir']}):")
        for i, r in enumerate(res["records"][:5], 1):
            src_tag = f"  src={r.get('pose_source', 'grid')}" if res.get("dock_engine", "grid") != "grid" else ""
            print(
                f"  #{i:2d}: IFDScore={r.get('r_psp_IFDScore', 0.0):10.3f}  "
                f"GScore={r['r_i_glide_gscore']:8.3f}  "
                f"PrimeE={r['r_psp_Prime_Energy']:10.2f}  "
                f"Ecoul={r['r_i_glide_ecoul']:8.3f}{src_tag}"
            )

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
