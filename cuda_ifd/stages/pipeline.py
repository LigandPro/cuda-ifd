"""Full end-to-end CUDA-IFD pipeline executing Standard, Extended IFD15, Membrane, Constrained & Covalent .inp workflows."""
import csv
import time
from pathlib import Path
import numpy as np

from schrodinger import structure
from cuda_ifd.ff_extract import extract_opls_from_structure, resolve_opls_version
from cuda_ifd.inp_parser import parse_ifd_inp
from cuda_ifd.stages.constraints import (
    ConstraintConfig,
    evaluate_and_filter_poses_with_constraints,
    parse_constraints_from_stage,
)
from cuda_ifd.stages.covalent import (
    CovalentSpec,
    parse_covalent_spec,
    tether_and_filter_covalent_poses,
)
from cuda_ifd.stages.docking import run_extended_initial_docking_gpu, run_glide_docking_batch_gpu
from cuda_ifd.stages.exact_opls4 import (
    eval_glide_redock_exact_batch,
    eval_prime_energy_exact_batch,
    eval_prime_refine_exact_batch,
    run_glide_initial_docking_exact,
)
from cuda_ifd.stages.flex_trim import (
    get_apo_receptor,
    parse_binding_site_coords,
    run_predict_flexibility_stage,
    run_trim_sidechains_stage,
    run_vdw_scaling_stage,
)
from cuda_ifd.stages.matcha_engine import (
    MatchaConfig,
    merge_hybrid_pose_pools,
    parse_matcha_config_from_spec,
    run_matcha_batch,
)
from cuda_ifd.stages.ml_engines import (
    ML_DIRECT_ENGINES,
    NEW_ML_ENGINES,
    run_ml_engine_batch,
)
from cuda_ifd.stages.membrane import MembraneSpec, detect_membrane_spec
from cuda_ifd.stages.pprep import run_pprep_stage
from cuda_ifd.stages.prime_refine import run_prime_refinement_batch_gpu


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p)


def _select_ligands(lig_file: Path, ligands_to_dock: str) -> list:
    all_ligs = list(structure.StructureReader(str(lig_file)))
    if not all_ligs:
        raise ValueError(f"No ligand structures found in {lig_file}")
    mode = (ligands_to_dock or "all").strip().lower()
    if mode in ("all", "self", ""):
        return all_ligs
    if mode.isdigit():
        idx = int(mode) - 1
        return [all_ligs[idx]] if 0 <= idx < len(all_ligs) else all_ligs[:1]
    return all_ligs


def _extract_cocrystal_ligand(receptor_st, binding_site: str):
    _, lig_keys = parse_binding_site_coords(receptor_st, binding_site)
    if not lig_keys:
        return None
    idxs = [a.index for a in receptor_st.atom if (a.chain, a.resnum) in lig_keys]
    return receptor_st.extract(idxs) if idxs else None


def _attach_pose_provenance(cplx, init_score: dict, include_props: bool) -> tuple[str, float | None]:
    pose_src = str(init_score.get("pose_source", "grid"))
    m_score = init_score.get("matcha_score")
    if include_props or pose_src != "grid":
        cplx.property["s_ifd_pose_source"] = pose_src
        if m_score is not None:
            cplx.property["r_matcha_ranking_score"] = float(m_score)
            cplx.property["r_matcha_cnn_score"] = float(init_score.get("matcha_cnn_score", 0.0))
            cplx.property["i_matcha_pb_passed"] = int(init_score.get("matcha_pb_count", 0))
    return pose_src, (float(m_score) if m_score is not None else None)


def filter_refined_complexes(
    refined_complexes: list[dict],
    keep_str: str,
    *,
    is_ml_engine: bool = False,
    min_ml_top_k: int = 5,
) -> list[dict]:
    if not refined_complexes:
        return []
    sorted_rc = sorted(refined_complexes, key=lambda x: x["prime_energy"])
    keep = keep_str.strip()
    if keep.endswith("#"):
        k_max = max(1, int(keep[:-1]))
        if not is_ml_engine:
            return sorted_rc[:k_max]
        ml_keep = sorted(refined_complexes, key=lambda x: x.get("stage1_rank", 10**9))[: min(min_ml_top_k, k_max)]
        kept_ids = {id(x) for x in ml_keep}
        merged = list(ml_keep)
        for item in sorted_rc:
            if len(merged) >= k_max:
                break
            if id(item) not in kept_ids:
                merged.append(item)
                kept_ids.add(id(item))
        merged.sort(key=lambda x: x["prime_energy"])
        return merged

    ewin = float(keep)
    emin = sorted_rc[0]["prime_energy"]
    survivors = [x for x in sorted_rc if (x["prime_energy"] - emin) <= ewin]
    if not is_ml_engine:
        return survivors
    kept_ids = {id(x) for x in survivors}
    ml_top = sorted(refined_complexes, key=lambda x: x.get("stage1_rank", 10**9))[:min_ml_top_k]
    for item in ml_top:
        if id(item) not in kept_ids:
            survivors.append(item)
            kept_ids.add(id(item))
    survivors.sort(key=lambda x: x["prime_energy"])
    return survivors


def run_ifd_pipeline(
    inp_path: str,
    out_dir: str | None = None,
    device_id: int = 0,
    opls_override: str | None = None,
    jobname_override: str | None = None,
    strict_opls: bool = False,
    scoring_mode: str = "auto",
    n_prime_cpus: int | None = None,
    n_glide_cpus: int | None = None,
    matcha_config: MatchaConfig | None = None,
    precomputed_matcha_poses: dict[int, tuple[list[dict], dict]] | None = None,
    stage3_mode: str | None = None,
    refine_engine: str = "cuda",
    refine_distance: float | None = None,
    refine_backbone: bool | None = None,
    refine_passes: int | None = None,
    debug: bool = False,
):
    """Run Standard/Extended/Membrane/Constrained/Covalent IFD on GPU with optional Matcha & exact OPLS4 scoring.

    scoring_mode:
      - "auto"  : uses official Schrodinger prime ENERGY + glide mininplace when .inp requests OPLS4/OPLS3e,
                  and pure GPU OPLS_2005 when .inp requests OPLS_2005.
      - "exact" : always evaluates final r_psp_Prime_Energy & r_i_glide_gscore via official Schrodinger
                  binaries in parallel (exact ~1e-5 kcal/mol Prime_Energy parity with OPLS4).
      - "gpu"   : 100% GPU OPLS_2005 execution (fastest, ~14-20 s per ligand).
    """
    t_start = time.perf_counter()
    spec = parse_ifd_inp(inp_path)
    out_path = Path(out_dir) if out_dir else spec.base_dir
    out_path.mkdir(parents=True, exist_ok=True)
    jobname = jobname_override or spec.options.get("JOBNAME") or Path(inp_path).stem

    if not spec.input_files:
        raise ValueError(f"No INPUT_FILE specified in {inp_path}")
    rec_path = _resolve_path(spec.base_dir, spec.input_files[0])
    receptor_raw = structure.StructureReader.read(str(rec_path))

    requested_opls = opls_override
    if not requested_opls:
        for stg in spec.stages:
            for k in ("OPLS_VERSION", "GRIDGEN_FORCEFIELD", "DOCKING_FORCEFIELD"):
                if k in stg.params:
                    requested_opls = stg.params[k]
                    break
            if requested_opls:
                break
    requested_opls = requested_opls or "OPLS_2005"
    norm_req = requested_opls.strip().upper().replace("-", "_")
    wants_f16 = norm_req not in ("OPLS_2005", "OPLS2005", "F14", "14")

    smode = (scoring_mode or "auto").strip().lower()
    use_exact_schrodinger = (smode == "exact") or (smode == "auto" and wants_f16)
    gpu_opls = resolve_opls_version(requested_opls, strict=(strict_opls and not use_exact_schrodinger))

    receptor_prep_kinds = {"PPREP", "TRIM_SIDECHAINS", "VDW_SCALING", "PREDICT_FLEXIBILITY"}
    prep_stages = []
    lig_stages = []
    seen_lig_stage = False
    for stg in spec.stages:
        if not seen_lig_stage and stg.kind in receptor_prep_kinds:
            prep_stages.append(stg)
        else:
            seen_lig_stage = True
            lig_stages.append(stg)

    receptor_full = receptor_raw.copy()
    receptor_dock = receptor_raw.copy()
    apo_complete = None
    apo_short = None
    apo_long = None
    per_atom_scale = None
    mutated_residues: list[str] = []
    stage_timings: list[tuple[str, float, str]] = []
    first_binding_site: str | None = None

    for stg in prep_stages:
        ts = time.perf_counter()
        kind = stg.kind
        p = stg.params

        if kind == "PPREP":
            rmsd_lim = float(p.get("RMSD", "0.18"))
            receptor_full, info = run_pprep_stage(
                receptor_full, rmsd_limit=rmsd_lim, opls_version=gpu_opls, device_id=device_id
            )
            receptor_dock = receptor_full.copy()
            stage_timings.append(
                ("PPREP", time.perf_counter() - ts, f"heavy_rmsd={info['heavy_rmsd']:.3f}A E={info['energy']:.1f}")
            )

        elif kind == "TRIM_SIDECHAINS":
            bs = p.get("BINDING_SITE") or first_binding_site or "ligand :400"
            if first_binding_site is None:
                first_binding_site = bs
            max_res = int(p["MAX_RESIDUES"]) if "MAX_RESIDUES" in p else None
            receptor_dock, mutated_residues = run_trim_sidechains_stage(
                receptor_full,
                bs,
                residues_mode=p.get("RESIDUES", "AUTO"),
                distance_cutoff=float(p.get("DISTANCE_CUTOFF", "5.0")),
                bfactor_cutoff=float(p.get("BFACTOR_CUTOFF", "40.0")),
                residues_to_omit=p.get("RESIDUES_TO_OMIT", ""),
                max_residues=max_res,
            )
            stage_timings.append(("TRIM_SIDECHAINS", time.perf_counter() - ts, f"trimmed={mutated_residues}"))

        elif kind == "VDW_SCALING":
            bs = p.get("BINDING_SITE") or first_binding_site or "ligand :400"
            if first_binding_site is None:
                first_binding_site = bs
            per_atom_scale, scaled_res = run_vdw_scaling_stage(
                receptor_full, bs, sa_cutoff=float(p.get("SA_CUTOFF", "20.0")), device_id=device_id
            )
            stage_timings.append(("VDW_SCALING", time.perf_counter() - ts, f"scaled_residues={len(scaled_res)}"))

        elif kind == "PREDICT_FLEXIBILITY":
            bs = p.get("BINDING_SITE") or first_binding_site or "ligand :400"
            if first_binding_site is None:
                first_binding_site = bs
            apo_complete, apo_short, apo_long, short_r, long_r = run_predict_flexibility_stage(
                receptor_full,
                bs,
                short_cutoff=float(p.get("SHORT_CUTOFF", "5.0")),
                long_cutoff=float(p.get("LONG_CUTOFF", "6.0")),
                salt_bridge_cutoff=float(p.get("SALT_BRIDGE_CUTOFF", "6.0")),
                salt_bridge_distance=float(p.get("SALT_BRIDGE_DISTANCE", "4.0")),
                salt_bridge_sasa=float(p.get("SALT_BRIDGE_SASA", "0.10")),
                max_atoms=int(p.get("MAX_ATOMS", "16")),
                residues_to_omit=p.get("RESIDUES_TO_OMIT", ""),
                device_id=device_id,
            )
            mutated_residues = sorted(set(short_r) | set(long_r))
            stage_timings.append(("PREDICT_FLEXIBILITY", time.perf_counter() - ts, f"short={short_r} long={long_r}"))

    lig_file = None
    ligands_to_dock = "all"
    top_cov_spec = parse_covalent_spec(spec.options)
    for stg in lig_stages:
        if "LIGAND_FILE" in stg.params and lig_file is None:
            lig_file = _resolve_path(spec.base_dir, stg.params["LIGAND_FILE"])
            ligands_to_dock = stg.params.get("LIGANDS_TO_DOCK", "all")
        if "BINDING_SITE" in stg.params and first_binding_site is None:
            first_binding_site = stg.params["BINDING_SITE"]
    first_binding_site = first_binding_site or "ligand :400"

    lig_list = _select_ligands(lig_file, ligands_to_dock) if lig_file else [None]
    eff_matcha = parse_matcha_config_from_spec(spec, matcha_config)
    dock_engine = eff_matcha.engine
    eff_stage3_mode = (stage3_mode or eff_matcha.stage3_mode or "mininplace").strip().lower()
    eff_refine_engine = (refine_engine or "cuda").strip().lower()
    if eff_refine_engine not in ("cuda", "prime", "none"):
        raise ValueError(f"Unsupported refine_engine: {refine_engine!r} (expected cuda|prime|none)")
    try:
        cocrystal_ref_lig = _extract_cocrystal_ligand(receptor_full, first_binding_site)
    except Exception:
        cocrystal_ref_lig = None

    cached_apo_dock = None
    cached_rec_cff = None
    cached_box_center = None

    initial_n_poses = 20
    for stg in lig_stages:
        if stg.kind == "INITIAL_DOCKING":
            initial_n_poses = 40
            break
        if stg.kind in ("GLIDE_DOCKING2", "COVALENT_DOCKING", "COVDOCK"):
            initial_n_poses = int(stg.params.get("DOCKING_POSES_PER_LIG", "20"))
            break

    matcha_poses_by_idx: dict[int, tuple[list[dict], dict]] = {}
    if dock_engine not in ("grid", "glide"):
        if apo_complete is None:
            try:
                apo_complete = get_apo_receptor(receptor_full, first_binding_site)
            except Exception:
                apo_complete = receptor_full.copy()
        if not eff_matcha.blind and cached_box_center is None:
            try:
                site_xyz, _ = parse_binding_site_coords(receptor_full, first_binding_site)
                if site_xyz is not None and len(site_xyz) > 0:
                    cached_box_center = site_xyz.mean(axis=0)
            except Exception:
                cached_box_center = None

        if precomputed_matcha_poses is not None:
            matcha_poses_by_idx = dict(precomputed_matcha_poses)
            stage_timings.append(
                (
                    "MATCHA_BATCH",
                    0.0,
                    f"reused precomputed poses for {len(matcha_poses_by_idx)} ligand(s) (engine={dock_engine})",
                )
            )
        elif dock_engine in ("matcha", "hybrid"):
            batch_items = []
            for idx_l, l_st in enumerate(lig_list):
                if l_st is None:
                    continue
                batch_items.append(
                    {
                        "uid": f"lig_{idx_l:04d}",
                        "lig_st": l_st,
                        "box_center": None if eff_matcha.blind else cached_box_center,
                        "max_poses": max(initial_n_poses, eff_matcha.n_samples),
                    }
                )
            m_res, m_meta = run_matcha_batch(
                apo_complete,
                batch_items,
                eff_matcha,
                device_id=device_id,
                max_poses_per_lig=max(initial_n_poses, eff_matcha.n_samples),
                debug=debug,
            )
            for idx_l in range(len(lig_list)):
                uid = f"lig_{idx_l:04d}"
                if uid in m_res:
                    matcha_poses_by_idx[idx_l] = m_res[uid]
            cache_lbl = "hit" if m_meta.get("esm_cache_hit") else "miss"
            blind_lbl = " blind" if m_meta.get("blind") else ""
            stage_timings.append(
                (
                    "MATCHA_BATCH",
                    m_meta.get("wall_time_s", 0.0),
                    f"ligands={len(batch_items)} samples={m_meta.get('n_samples', eff_matcha.n_samples)} "
                    f"esm_cache={cache_lbl}({m_meta.get('esm_time_s', 0.0):.2f}s) "
                    f"inf={m_meta.get('inference_time_s', 0.0):.2f}s gnina={m_meta.get('gnina_time_s', 0.0):.2f}s{blind_lbl}",
                )
            )
        elif dock_engine in NEW_ML_ENGINES:
            batch_items = []
            for idx_l, l_st in enumerate(lig_list):
                if l_st is None:
                    continue
                batch_items.append(
                    {
                        "uid": f"lig_{idx_l:04d}",
                        "lig_st": l_st,
                        "box_center": None if eff_matcha.blind else cached_box_center,
                        "max_poses": max(initial_n_poses, eff_matcha.n_samples),
                    }
                )
            m_res, m_meta = run_ml_engine_batch(
                dock_engine,
                apo_complete,
                batch_items,
                eff_matcha,
                device_id=device_id,
                max_poses_per_lig=max(initial_n_poses, eff_matcha.n_samples),
                inp_path=Path(inp_path),
                debug=debug,
            )
            for idx_l in range(len(lig_list)):
                uid = f"lig_{idx_l:04d}"
                if uid in m_res:
                    matcha_poses_by_idx[idx_l] = m_res[uid]
            stage_timings.append(
                (
                    f"ML_STAGE1_{dock_engine.upper()}",
                    m_meta.get("wall_time_s", 0.0),
                    f"engine={dock_engine} ligands={len(batch_items)} samples={m_meta.get('n_samples', eff_matcha.n_samples)}",
                )
            )

    all_final_records: list[dict] = []
    scoring_spec = None

    for lig_idx, lig_st in enumerate(lig_list):
        lig_title = (lig_st.title.strip() if lig_st and lig_st.title else f"ligand_{lig_idx + 1}")
        lig_cff = None
        if lig_st is not None:
            lig_cff, _, _ = extract_opls_from_structure(lig_st, gpu_opls, assign_vsgb=False)

        docked_poses: list[dict] = []
        refined_complexes: list[dict] = []
        lig_final_records: list[dict] = []
        res_list_cutoff = 5.0
        res_to_add = ""
        res_to_omit = ""
        dock_stage_seen = 0
        covalent_meta: dict | None = None
        active_cov_spec: CovalentSpec = top_cov_spec
        active_membrane: MembraneSpec = MembraneSpec(enabled=False)
        exact_prime_pending = False
        tag = "" if len(lig_list) == 1 else f"[lig {lig_idx + 1}/{len(lig_list)}:{lig_title}] "

        for stg in lig_stages:
            ts = time.perf_counter()
            kind = stg.kind
            p = stg.params

            if kind == "INITIAL_DOCKING":
                bs = p.get("BINDING_SITE", first_binding_site)
                cons_cfg = parse_constraints_from_stage(p, spec.base_dir)
                if cached_box_center is None and not (dock_engine in ML_DIRECT_ENGINES and eff_matcha.blind):
                    try:
                        site_xyz, _ = parse_binding_site_coords(receptor_full, bs)
                        cached_box_center = site_xyz.mean(axis=0)
                    except Exception:
                        if dock_engine not in ML_DIRECT_ENGINES:
                            raise
                if apo_complete is None:
                    apo_complete = get_apo_receptor(receptor_full, bs)
                apo_mut = apo_long if apo_long is not None else apo_complete
                variants = [v.strip() for v in p.get("VARIANTS_TO_RUN", "A,B,C,D,E,F,G").split(",") if v.strip()]
                max_ext_poses = 40

                m_poses_raw, m_stats = matcha_poses_by_idx.get(lig_idx, ([], {}))
                if dock_engine in ML_DIRECT_ENGINES:
                    docked_poses = list(m_poses_raw)
                    if cons_cfg.is_active():
                        docked_poses = evaluate_and_filter_poses_with_constraints(
                            docked_poses, apo_complete, lig_st, cons_cfg, ref_lig_st=cocrystal_ref_lig
                        )
                    docked_poses = docked_poses[:max_ext_poses]
                    stage_timings.append(
                        (
                            f"INITIAL_DOCKING_{dock_engine.upper()}",
                            time.perf_counter() - ts,
                            f"{tag}poses={len(docked_poses)} pb4={m_stats.get('n_pb4', 0)}/{m_stats.get('n_raw', 0)} "
                            f"best_score={m_stats.get('best_score', 0.0):.2f} cnn={m_stats.get('best_cnn', 0.0):.2f}",
                        )
                    )
                elif dock_engine == "glide":
                    docked_poses = run_glide_initial_docking_exact(
                        apo_mut,
                        lig_st,
                        cached_box_center,
                        inner_box=float(p.get("INNERBOX", "10.0")),
                        outer_box=28.0,
                        recep_vscale=0.50,
                        lig_vscale=0.50,
                        opls_version=requested_opls,
                        n_poses=max_ext_poses,
                        constraint_cfg=cons_cfg.to_glide_dict() if cons_cfg.is_active() else None,
                    )[:max_ext_poses]
                    best_gs = docked_poses[0]["score"]["gscore"] if docked_poses else 0.0
                    stage_timings.append(
                        (
                            "INITIAL_DOCKING_GLIDE",
                            time.perf_counter() - ts,
                            f"{tag}poses={len(docked_poses)} best_gscore={best_gs:.2f} [schrodinger-glide]",
                        )
                    )
                else:
                    grid_poses = run_extended_initial_docking_gpu(
                        apo_complete,
                        apo_mut,
                        per_atom_scale,
                        cached_box_center,
                        lig_st,
                        lig_cff,
                        variants=variants,
                        inner_box=float(p.get("INNERBOX", "10.0")),
                        opls_version=gpu_opls,
                        max_total_poses=max_ext_poses,
                        device_id=device_id,
                    )
                    for gp in grid_poses:
                        gp["score"]["pose_source"] = "grid"
                    if cons_cfg.is_active():
                        grid_poses = evaluate_and_filter_poses_with_constraints(
                            grid_poses, apo_complete, lig_st, cons_cfg, ref_lig_st=cocrystal_ref_lig
                        )
                    if dock_engine == "hybrid":
                        m_filt = list(m_poses_raw)
                        if cons_cfg.is_active():
                            m_filt = evaluate_and_filter_poses_with_constraints(
                                m_filt, apo_complete, lig_st, cons_cfg, ref_lig_st=cocrystal_ref_lig
                            )
                        docked_poses, h_stats = merge_hybrid_pose_pools(
                            m_filt,
                            grid_poses,
                            lig_st,
                            max_poses=max_ext_poses,
                        )
                        stage_timings.append(
                            (
                                "INITIAL_DOCKING_HYBRID",
                                time.perf_counter() - ts,
                                f"{tag}variants={','.join(variants)} poses={len(docked_poses)} "
                                f"(matcha={h_stats['matcha_kept']} grid={h_stats['grid_kept']})",
                            )
                        )
                    else:
                        docked_poses = grid_poses
                        stage_timings.append(
                            (
                                "INITIAL_DOCKING",
                                time.perf_counter() - ts,
                                f"{tag}variants={','.join(variants)} poses={len(docked_poses)}",
                            )
                        )
                dock_stage_seen += 1

            elif kind in ("GLIDE_DOCKING2", "COVALENT_DOCKING", "COVDOCK"):
                cons_cfg = parse_constraints_from_stage(p, spec.base_dir)
                stage_cov = parse_covalent_spec(p, stage_kind=kind)
                if stage_cov.enabled:
                    active_cov_spec = stage_cov

                inner_box = float(p.get("INNERBOX", "10.0"))
                r_vscale = float(p.get("GRIDGEN_RECEP_VSCALE", "0.50" if dock_stage_seen == 0 else "1.00"))
                r_ccut = float(p.get("GRIDGEN_RECEP_CCUT", "0.25"))
                l_vscale = float(p.get("DOCKING_LIG_VSCALE", "0.50" if dock_stage_seen == 0 else "0.80"))
                l_ccut = float(p.get("DOCKING_LIG_CCUT", "0.15"))
                cv_cut = float(p.get("DOCKING_CV_CUTOFF", "100.0" if dock_stage_seen == 0 else "0.0"))
                n_poses = int(p.get("DOCKING_POSES_PER_LIG", "20" if dock_stage_seen == 0 else "1"))
                precision = p.get("DOCKING_PRECISION", "SP")

                if dock_stage_seen == 0:
                    bs = p.get("BINDING_SITE", first_binding_site)
                    if cached_box_center is None and not (dock_engine in ML_DIRECT_ENGINES and eff_matcha.blind):
                        try:
                            site_xyz, _ = parse_binding_site_coords(receptor_full, bs)
                            cached_box_center = site_xyz.mean(axis=0)
                        except Exception:
                            if dock_engine not in ML_DIRECT_ENGINES:
                                raise
                    if cached_apo_dock is None:
                        try:
                            cached_apo_dock = get_apo_receptor(receptor_dock, bs)
                            apo_complete = get_apo_receptor(receptor_full, bs)
                        except Exception:
                            cached_apo_dock = receptor_dock.copy()
                            apo_complete = receptor_full.copy()
                        if dock_engine not in ML_DIRECT_ENGINES:
                            if dock_engine != "glide":
                                cached_rec_cff, _, _ = extract_opls_from_structure(
                                    cached_apo_dock, gpu_opls, assign_vsgb=False
                                )

                    m_poses_raw, m_stats = matcha_poses_by_idx.get(lig_idx, ([], {}))
                    extra = ""
                    if cons_cfg.is_active():
                        extra += " [constrained]"
                    if active_cov_spec.enabled:
                        extra += f" [covalent {active_cov_spec.residue_spec}]"

                    if dock_engine in ML_DIRECT_ENGINES:
                        docked_poses = list(m_poses_raw)
                        if cons_cfg.is_active():
                            docked_poses = evaluate_and_filter_poses_with_constraints(
                                docked_poses, apo_complete, lig_st, cons_cfg, ref_lig_st=cocrystal_ref_lig
                            )
                        if active_cov_spec.enabled:
                            docked_poses, covalent_meta = tether_and_filter_covalent_poses(
                                docked_poses, apo_complete, lig_st, active_cov_spec
                            )
                        docked_poses = docked_poses[:n_poses]
                        stage_timings.append(
                            (
                                f"{kind}_{dock_engine.upper()}_INIT",
                                time.perf_counter() - ts,
                                f"{tag}poses={len(docked_poses)} pb4={m_stats.get('n_pb4', 0)}/{m_stats.get('n_raw', 0)} "
                                f"best_score={m_stats.get('best_score', 0.0):.2f} cnn={m_stats.get('best_cnn', 0.0):.2f}{extra}",
                            )
                        )
                    elif dock_engine == "glide":
                        glide_poses = run_glide_initial_docking_exact(
                            cached_apo_dock,
                            lig_st,
                            cached_box_center,
                            inner_box=inner_box,
                            outer_box=28.0,
                            recep_vscale=r_vscale,
                            recep_ccut=r_ccut,
                            lig_vscale=l_vscale,
                            lig_ccut=l_ccut,
                            cv_cutoff=cv_cut,
                            precision=precision,
                            opls_version=requested_opls,
                            n_poses=n_poses,
                            constraint_cfg=cons_cfg.to_glide_dict() if cons_cfg.is_active() else None,
                        )
                        if active_cov_spec.enabled:
                            glide_poses, covalent_meta = tether_and_filter_covalent_poses(
                                glide_poses, apo_complete, lig_st, active_cov_spec
                            )
                        docked_poses = glide_poses[:n_poses]
                        best_gs = docked_poses[0]["score"]["gscore"] if docked_poses else 0.0
                        stage_timings.append(
                            (
                                f"{kind}_GLIDE_INIT",
                                time.perf_counter() - ts,
                                f"{tag}poses={len(docked_poses)} best_gscore={best_gs:.2f} [schrodinger-glide]{extra}",
                            )
                        )
                    else:
                        grid_poses = run_glide_docking_batch_gpu(
                            [cached_apo_dock],
                            [cached_rec_cff],
                            [cached_box_center],
                            lig_st,
                            lig_cff,
                            inner_box=inner_box,
                            outer_box=28.0,
                            recep_vscale=r_vscale,
                            recep_ccut=r_ccut,
                            lig_vscale=l_vscale,
                            lig_ccut=l_ccut,
                            cv_cutoff=cv_cut,
                            n_out_poses=max(n_poses, 30 if (cons_cfg.is_active() or active_cov_spec.enabled) else n_poses),
                            n_init_poses=65536,
                            n_refine_poses=768,
                            min_steps=120,
                            rmsd_dedup=0.6,
                            seed=42 + lig_idx * 97,
                            device_id=device_id,
                        )[0]
                        for gp in grid_poses:
                            gp["score"]["pose_source"] = "grid"
                        if cons_cfg.is_active():
                            grid_poses = evaluate_and_filter_poses_with_constraints(
                                grid_poses, cached_apo_dock, lig_st, cons_cfg, ref_lig_st=cocrystal_ref_lig
                            )
                        if active_cov_spec.enabled:
                            grid_poses, covalent_meta = tether_and_filter_covalent_poses(
                                grid_poses, apo_complete, lig_st, active_cov_spec
                            )
                        if dock_engine == "hybrid":
                            m_filt = list(m_poses_raw)
                            if cons_cfg.is_active():
                                m_filt = evaluate_and_filter_poses_with_constraints(
                                    m_filt, apo_complete, lig_st, cons_cfg, ref_lig_st=cocrystal_ref_lig
                                )
                            if active_cov_spec.enabled:
                                m_filt, cov_m = tether_and_filter_covalent_poses(
                                    m_filt, apo_complete, lig_st, active_cov_spec
                                )
                                if covalent_meta is None:
                                    covalent_meta = cov_m
                            docked_poses, h_stats = merge_hybrid_pose_pools(
                                m_filt,
                                grid_poses,
                                lig_st,
                                max_poses=n_poses,
                            )
                            best_gs = min((x["score"]["gscore"] for x in docked_poses), default=0.0)
                            stage_timings.append(
                                (
                                    f"{kind}_HYBRID_INIT",
                                    time.perf_counter() - ts,
                                    f"{tag}poses={len(docked_poses)} (matcha={h_stats['matcha_kept']} grid={h_stats['grid_kept']}) "
                                    f"best_gscore={best_gs:.2f}{extra}",
                                )
                            )
                        else:
                            docked_poses = grid_poses[:n_poses]
                            best_gs = docked_poses[0]["score"]["gscore"] if docked_poses else 0.0
                            stage_timings.append(
                                (
                                    f"{kind}_INIT",
                                    time.perf_counter() - ts,
                                    f"{tag}poses={len(docked_poses)} best_gscore={best_gs:.2f}{extra}",
                                )
                            )
                else:
                    if exact_prime_pending and refined_complexes:
                        ts_pe = time.perf_counter()
                        refined_complexes = eval_prime_energy_exact_batch(
                            refined_complexes,
                            opls_version=requested_opls,
                            use_membrane=active_membrane.enabled,
                            membrane_params=active_membrane.to_dict(),
                            n_workers=n_prime_cpus,
                        )
                        exact_prime_pending = False
                        min_pe = min((x["prime_energy"] for x in refined_complexes), default=0.0)
                        stage_timings.append(
                            ("PRIME_EXACT_SCORE", time.perf_counter() - ts_pe, f"{tag}complexes={len(refined_complexes)} min_PrimeE={min_pe:.2f} [exact-{requested_opls}]")
                        )
                    recs = [rc["receptor_st"] for rc in refined_complexes]
                    lig_final_records = []
                    if use_exact_schrodinger and recs and covalent_meta is None:
                        exact_res = eval_glide_redock_exact_batch(
                            refined_complexes,
                            lig_st,
                            inner_box=inner_box,
                            recep_vscale=r_vscale,
                            recep_ccut=r_ccut,
                            lig_vscale=l_vscale,
                            lig_ccut=l_ccut,
                            cv_cutoff=cv_cut,
                            precision=precision,
                            opls_version=requested_opls,
                            constraint_cfg=cons_cfg.to_glide_dict() if cons_cfg.is_active() else None,
                            n_workers=n_glide_cpus,
                            stage3_mode=eff_stage3_mode,
                        )
                    else:
                        exact_res = [None] * len(refined_complexes)

                    base_rec_cff = None
                    if recs and any(x is None for x in exact_res):
                        base_rec_cff, _, _ = extract_opls_from_structure(recs[0], gpu_opls, assign_vsgb=False)

                    for idx_r, (rc_item, ex_pose) in enumerate(zip(refined_complexes, exact_res)):
                        if ex_pose is not None:
                            cplx = rc_item["complex_st"].copy()
                            n_rec_atoms = rc_item["receptor_st"].atom_total
                            xyz = np.array(cplx.getXYZ(), dtype=np.float64)
                            xyz[n_rec_atoms:, :] = ex_pose["coords"]
                            cplx.setXYZ(xyz)
                            cplx.property["r_i_glide_gscore"] = ex_pose["gscore"]
                            cplx.property["r_i_docking_score"] = ex_pose["docking_score"]
                            cplx.property["r_i_glide_evdw"] = ex_pose["evdw"]
                            cplx.property["r_i_glide_ecoul"] = ex_pose["ecoul"]
                            cplx.property["r_i_glide_hbond"] = ex_pose["hbond"]
                            cplx.property["r_i_glide_lipo"] = ex_pose["lipo"]
                            cplx.property["r_i_glide_emodel"] = ex_pose["emodel"]
                            cplx.property["r_psp_Prime_Energy"] = float(rc_item["prime_energy"])
                            pose_src, m_err = _attach_pose_provenance(
                                cplx, rc_item.get("initial_dock", {}), include_props=(dock_engine != "grid")
                            )
                            lig_final_records.append(
                                {
                                    "entry": idx_r + 1,
                                    "ligand_title": lig_title,
                                    "complex_st": cplx,
                                    "r_i_glide_gscore": ex_pose["gscore"],
                                    "r_i_glide_ecoul": ex_pose["ecoul"],
                                    "r_i_glide_evdw": ex_pose["evdw"],
                                    "r_psp_Prime_Energy": float(rc_item["prime_energy"]),
                                    "pose_source": pose_src,
                                    "matcha_error": m_err,
                                }
                            )
                            continue

                        lig_seeded = lig_st.copy()
                        lig_seeded.setXYZ(rc_item["ligand_coords"])
                        center = rc_item["ligand_coords"].mean(axis=0)
                        rposes = run_glide_docking_batch_gpu(
                            [rc_item["receptor_st"]],
                            [base_rec_cff],
                            [center],
                            lig_seeded,
                            lig_cff,
                            inner_box=inner_box,
                            outer_box=26.0,
                            recep_vscale=r_vscale,
                            recep_ccut=r_ccut,
                            lig_vscale=l_vscale,
                            lig_ccut=l_ccut,
                            cv_cutoff=cv_cut,
                            n_out_poses=max(1, n_poses),
                            n_init_poses=16384,
                            n_refine_poses=256,
                            min_steps=120,
                            rmsd_dedup=0.5,
                            seed=777 + lig_idx * 1009 + idx_r * 13,
                            device_id=device_id,
                        )[0]
                        if cons_cfg.is_active() and rposes:
                            rposes = evaluate_and_filter_poses_with_constraints(
                                rposes, rc_item["receptor_st"], lig_st, cons_cfg, ref_lig_st=cocrystal_ref_lig
                            )
                        if not rposes:
                            continue
                        best = rposes[0]
                        cplx = rc_item["complex_st"].copy()
                        if covalent_meta is None:
                            n_rec_atoms = rc_item["receptor_st"].atom_total
                            xyz = np.array(cplx.getXYZ(), dtype=np.float64)
                            xyz[n_rec_atoms:, :] = best["coords"]
                            cplx.setXYZ(xyz)
                        else:
                            pre_gs = float(rc_item.get("initial_dock", {}).get("gscore_noncov", best["score"]["gscore"]))
                            cdock_aff = 0.5 * (pre_gs + float(best["score"]["gscore"]))
                            cplx.property["r_cdock_affinity"] = cdock_aff

                        cplx.property["r_i_glide_gscore"] = float(best["score"]["gscore"])
                        cplx.property["r_i_glide_ecoul"] = float(best["score"]["ecoul"])
                        cplx.property["r_i_glide_evdw"] = float(best["score"]["evdw"])
                        cplx.property["r_i_docking_score"] = float(best["score"]["gscore"])
                        cplx.property["r_psp_Prime_Energy"] = float(rc_item["prime_energy"])
                        if "constraints_met" in best:
                            cplx.property["i_cuda_ifd_constraints_met"] = int(best["constraints_met"])
                            cplx.property["r_cuda_ifd_core_rmsd"] = float(best.get("core_rmsd", 0.0))
                        pose_src, m_err = _attach_pose_provenance(
                            cplx, rc_item.get("initial_dock", {}), include_props=(dock_engine != "grid")
                        )
                        lig_final_records.append(
                            {
                                "entry": idx_r + 1,
                                "ligand_title": lig_title,
                                "complex_st": cplx,
                                "r_i_glide_gscore": float(best["score"]["gscore"]),
                                "r_i_glide_ecoul": float(best["score"]["ecoul"]),
                                "r_i_glide_evdw": float(best["score"]["evdw"]),
                                "r_psp_Prime_Energy": float(rc_item["prime_energy"]),
                                "pose_source": pose_src,
                                "matcha_error": m_err,
                            }
                        )
                    best_g = min((r["r_i_glide_gscore"] for r in lig_final_records), default=0.0)
                    mode_lbl = f"exact-{requested_opls}" if (use_exact_schrodinger and covalent_meta is None) else "gpu"
                    stage_timings.append(
                        (
                            "GLIDE_DOCKING2_REDOCK",
                            time.perf_counter() - ts,
                            f"{tag}mode={mode_lbl} receptors={len(recs)} redocked={len(lig_final_records)} best_gscore={best_g:.2f}",
                        )
                    )
                dock_stage_seen += 1

            elif kind == "COMPILE_RESIDUE_LIST":
                res_list_cutoff = float(refine_distance) if refine_distance is not None else float(p.get("DISTANCE_CUTOFF", "5.0"))
                res_to_add = p.get("RESIDUES_TO_ADD", "")
                res_to_omit = p.get("RESIDUES_TO_OMIT", "")
                stage_timings.append(("COMPILE_RESIDUE_LIST", time.perf_counter() - ts, f"{tag}cutoff={res_list_cutoff}A"))

            elif kind in ("PRIME_REFINEMENT", "PRIME_SIDECHAIN", "PRIME_MINIMIZATION"):
                if refine_distance is not None:
                    res_list_cutoff = float(refine_distance)
                n_passes = int(refine_passes) if refine_passes is not None else int(p.get("NUMBER_OF_PASSES", "1"))
                refine_bb = bool(refine_backbone) if refine_backbone is not None else (p.get("REFINE_BACKBONE", "no").lower() in ("yes", "true", "1"))
                if apo_complete is None:
                    apo_complete = get_apo_receptor(receptor_full, first_binding_site)
                active_membrane = detect_membrane_spec(apo_complete, p, base_dir=spec.base_dir)
                if docked_poses:
                    if eff_refine_engine == "prime":
                        refined_complexes = eval_prime_refine_exact_batch(
                            apo_complete,
                            lig_st,
                            docked_poses,
                            distance_cutoff=res_list_cutoff,
                            mutated_residues=mutated_residues,
                            residues_to_add=res_to_add,
                            residues_to_omit=res_to_omit,
                            opls_version=requested_opls,
                            refine_backbone=refine_bb,
                            use_membrane=active_membrane.enabled,
                            membrane_params=active_membrane.to_dict(),
                            covalent_meta=covalent_meta,
                            n_workers=n_prime_cpus,
                        )
                        for rank_idx, rc_item in enumerate(refined_complexes):
                            rc_item["stage1_rank"] = rank_idx
                        exact_prime_pending = False
                    elif eff_refine_engine == "none":
                        tmpl = apo_complete.copy()
                        n_rec = tmpl.atom_total
                        lig_copy = lig_st.copy()
                        for a in lig_copy.atom:
                            a.chain = "Z"
                            a.resnum = 999
                        tmpl.extend(lig_copy)
                        cff_sp, _, _ = extract_opls_from_structure(tmpl, gpu_opls, assign_vsgb=True, membrane_spec=active_membrane)
                        base_xyz = np.array(tmpl.getXYZ(), dtype=np.float64)
                        B = len(docked_poses)
                        coords_b = np.repeat(base_xyz[None, :, :], B, axis=0)
                        for b_idx, dp in enumerate(docked_poses):
                            coords_b[b_idx, n_rec:, :] = dp["coords"]
                        _, sp_energies = cff_sp.minimize_batch_gpu(
                            coords_b, mobile_batch=np.zeros((B, tmpl.atom_total), dtype=np.int32),
                            max_iters=0, grad_tol=1.0, use_vsgb=1, nb_cutoff=40.0, device_id=device_id, fast=True,
                        )
                        refined_complexes = []
                        for b_idx, dp in enumerate(docked_poses):
                            cplx_b = tmpl.copy()
                            cplx_b.setXYZ(coords_b[b_idx])
                            pe_val = float(sp_energies[b_idx]["total"])
                            cplx_b.property["r_psp_Prime_Energy"] = pe_val
                            refined_complexes.append({
                                "complex_st": cplx_b,
                                "receptor_st": apo_complete.copy(),
                                "ligand_coords": np.array(dp["coords"], dtype=np.float64).copy(),
                                "prime_energy": pe_val,
                                "energy_breakdown": sp_energies[b_idx],
                                "initial_dock": dp["score"],
                                "active_residues": [],
                                "stage1_rank": b_idx,
                            })
                        exact_prime_pending = bool(use_exact_schrodinger)
                    else:
                        refined_complexes, _ = run_prime_refinement_batch_gpu(
                            apo_complete,
                            lig_st,
                            docked_poses,
                            distance_cutoff=res_list_cutoff,
                            mutated_residues=mutated_residues,
                            residues_to_add=res_to_add,
                            residues_to_omit=res_to_omit,
                            n_passes=n_passes,
                            opls_version=gpu_opls,
                            refine_backbone=refine_bb,
                            device_id=device_id,
                            membrane_spec=active_membrane,
                            covalent_meta=covalent_meta,
                        )
                        for rank_idx, rc_item in enumerate(refined_complexes):
                            rc_item["stage1_rank"] = rank_idx
                        exact_prime_pending = bool(use_exact_schrodinger)
                else:
                    refined_complexes = []
                    exact_prime_pending = False
                min_pe = min((x["prime_energy"] for x in refined_complexes), default=0.0)
                mem_tag = f" [membrane z={active_membrane.z_min:.1f}..{active_membrane.z_max:.1f}]" if active_membrane.enabled else ""
                cov_tag = " [covalent]" if covalent_meta is not None else ""
                ref_tag = f" [refine={eff_refine_engine} r={res_list_cutoff:.1f}A{' bb' if refine_bb else ''}]"
                stage_timings.append(
                    (kind, time.perf_counter() - ts, f"{tag}complexes={len(refined_complexes)} min_PrimeE={min_pe:.2f}{ref_tag}{mem_tag}{cov_tag}")
                )

            elif kind == "SORT_AND_FILTER":
                keep_str = p.get("POSE_KEEP", "20#").strip()
                refined_complexes = filter_refined_complexes(
                    refined_complexes,
                    keep_str,
                    is_ml_engine=(dock_engine != "grid"),
                )
                stage_timings.append(
                    ("SORT_AND_FILTER", time.perf_counter() - ts, f"{tag}keep={keep_str} remaining={len(refined_complexes)}")
                )
                if exact_prime_pending and refined_complexes:
                    ts_pe = time.perf_counter()
                    refined_complexes = eval_prime_energy_exact_batch(
                        refined_complexes,
                        opls_version=requested_opls,
                        use_membrane=active_membrane.enabled,
                        membrane_params=active_membrane.to_dict(),
                        n_workers=n_prime_cpus,
                    )
                    exact_prime_pending = False
                    min_pe = min((x["prime_energy"] for x in refined_complexes), default=0.0)
                    stage_timings.append(
                        ("PRIME_EXACT_SCORE", time.perf_counter() - ts_pe, f"{tag}complexes={len(refined_complexes)} min_PrimeE={min_pe:.2f} [exact-{requested_opls}]")
                    )

            elif kind == "SCORING":
                scoring_spec = stg

        if exact_prime_pending and refined_complexes:
            refined_complexes = eval_prime_energy_exact_batch(
                refined_complexes,
                opls_version=requested_opls,
                use_membrane=active_membrane.enabled,
                membrane_params=active_membrane.to_dict(),
                n_workers=n_prime_cpus,
            )
            exact_prime_pending = False

        # If a covalent workflow has no second GLIDE_DOCKING2 redock stage, materialize records from refined_complexes
        if not lig_final_records and refined_complexes:
            for idx_r, rc_item in enumerate(refined_complexes):
                gs = float(rc_item.get("initial_dock", {}).get("gscore", 0.0))
                cplx = rc_item["complex_st"].copy()
                cplx.property["r_i_glide_gscore"] = gs
                cplx.property["r_psp_Prime_Energy"] = float(rc_item["prime_energy"])
                if covalent_meta is not None:
                    cplx.property["r_cdock_affinity"] = gs
                pose_src, m_err = _attach_pose_provenance(
                    cplx, rc_item.get("initial_dock", {}), include_props=(dock_engine != "grid")
                )
                lig_final_records.append(
                    {
                        "entry": idx_r + 1,
                        "ligand_title": lig_title,
                        "complex_st": cplx,
                        "r_i_glide_gscore": gs,
                        "r_i_glide_ecoul": float(rc_item.get("initial_dock", {}).get("ecoul", 0.0)),
                        "r_i_glide_evdw": float(rc_item.get("initial_dock", {}).get("evdw", 0.0)),
                        "r_psp_Prime_Energy": float(rc_item["prime_energy"]),
                        "pose_source": pose_src,
                        "matcha_error": m_err,
                    }
                )

        all_final_records.extend(lig_final_records)

    if scoring_spec is not None:
        ts = time.perf_counter()
        p = scoring_spec.params
        score_name = p.get("SCORE_NAME", "r_psp_IFDScore")
        report_file = out_path / p.get("REPORT_FILE", "report.csv")
        terms = scoring_spec.terms or [(1.0, "r_i_glide_gscore", 0), (0.05, "r_psp_Prime_Energy", 1)]

        for rec in all_final_records:
            sc = 0.0
            for coeff, prop, _lvl in terms:
                sc += coeff * float(rec.get(prop, rec["complex_st"].property.get(prop, 0.0)))
            rec[score_name] = sc
            rec["complex_st"].property[score_name] = sc

        all_final_records.sort(key=lambda r: r[score_name])

        with report_file.open("w", newline="") as fh:
            writer = csv.writer(fh)
            include_src = dock_engine != "grid"
            header = ["Entry", "Ligand", score_name] + [prop for _, prop, _ in terms] + ["File"]
            if include_src:
                header.extend(["PoseSource", "MatchaScore"])
            writer.writerow(header)
            for rank, rec in enumerate(all_final_records, 1):
                row = [rank, rec.get("ligand_title", "ligand"), f"{rec[score_name]:.4f}"]
                for _, prop, _ in terms:
                    row.append(f"{rec[prop]:.4f}")
                row.append(f"{jobname}-out.maegz")
                if include_src:
                    row.append(rec.get("pose_source", "grid"))
                    me = rec.get("matcha_error")
                    row.append(f"{me:.4f}" if me is not None else "")
                writer.writerow(row)

        out_maegz = out_path / f"{jobname}-out.maegz"
        with structure.StructureWriter(str(out_maegz)) as writer:
            for rec in all_final_records:
                writer.append(rec["complex_st"])

        best_msg = f"best_{score_name}={all_final_records[0][score_name]:.3f}" if all_final_records else "0"
        stage_timings.append(("SCORING", time.perf_counter() - ts, f"scored={len(all_final_records)} {best_msg}"))

    total_time = time.perf_counter() - t_start
    return {
        "jobname": jobname,
        "total_time_s": total_time,
        "stage_timings": stage_timings,
        "records": all_final_records,
        "out_dir": str(out_path),
        "dock_engine": dock_engine,
        "refine_engine": eff_refine_engine,
    }
