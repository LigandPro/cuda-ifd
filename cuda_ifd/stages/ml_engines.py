"""Stage-1 ML pose engines (Matcha ch-564000, BALMUS, SigMatcha, and external SDFs)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
import numpy as np

from cuda_ifd.stages.matcha_engine import (
    MatchaConfig,
    _build_isolated_worker_env,
    _export_ligand_heavy_sdf,
    _export_receptor_pdb,
    filter_and_rank_matcha_poses,
)

VALID_DOCK_ENGINES = (
    "grid",
    "glide",
    "matcha",
    "hybrid",
    "matcha564k",
    "balmus",
    "sigmatcha",
    "sigmatcha484k",
    "external",
)

ML_DIRECT_ENGINES = (
    "matcha",
    "matcha564k",
    "balmus",
    "sigmatcha",
    "sigmatcha484k",
    "external",
)

NEW_ML_ENGINES = (
    "matcha564k",
    "balmus",
    "sigmatcha",
    "sigmatcha484k",
    "external",
)

ELEM_TO_Z = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "NA": 11, "MG": 12,
    "SI": 14, "P": 15, "S": 16, "CL": 17, "K": 19, "CA": 20, "MN": 25,
    "FE": 26, "ZN": 30, "SE": 34, "BR": 35, "I": 53,
}

DEFAULT_UV_PYTHON = "/home/nikolenko/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12"

DEFAULT_ENGINE_PATHS: dict[str, dict[str, list[str]]] = {
    "matcha564k": {
        "repo": [
            "/mnt/ligandpro/data/esevriugov/docking_constrained",
            "/home/nikolenko/work/Projects/docking_constrained",
        ],
        "checkpoint": [
            "/mnt/ligandpro/data/dfrolova/matcha/train/2026-10-25-09:53:38-fixed_negative_allflowr_pseudo_sampler04/ch-564000",
            "/mnt/ligandpro/data/dfrolova/matcha/train/2026-10-25-09:53:38-fixed_negative_allflowr_pseudo_sampler04/ch-334800",
        ],
        "python": [
            "/mnt/ligandpro/data/esevriugov/docking/.venv/bin/python",
            DEFAULT_UV_PYTHON,
        ],
    },
    "balmus": {
        "repo": [
            "/mnt/ligandpro/data/esevriugov/docking/inference_results/fragment_afdb_ema124_20261110_launch/stage",
            "/mnt/ligandpro/data/esevriugov/docking",
        ],
        "checkpoint": [
            "/mnt/ligandpro/data/esevriugov/docking/train_results/2026-11-10-12:12:42-pocket-fragment-base-original-afdb20-fixedcache-bn50-no-neg-ema-124ep-20261110",
        ],
        "checkpoint_half": [
            "/mnt/ligandpro/data/esevriugov/docking/train_results/2026-11-10-12:12:42-pocket-fragment-half-original-afdb20-fixedcache-bn50-no-neg-ema-124ep-20261110",
        ],
        "python": [
            "/mnt/ligandpro/data/esevriugov/docking/.venv/bin/python",
            DEFAULT_UV_PYTHON,
        ],
        "site_packages": [
            "/mnt/ligandpro/data/esevriugov/docking/.venv/lib/python3.12/site-packages",
        ],
    },
    "sigmatcha": {
        "repo": [
            "/mnt/ligandpro/data/talgat/fragmatcha-v1-icml-eval/source",
        ],
        "checkpoint": [
            "/mnt/ligandpro/data/talgat/fragmatcha-v1-icml-eval/table1_stereofix/posebusters/run/checkpoint-330000",
            "/mnt/ligandpro/data/talgat/fragmatcha-v1-icml-eval/table1_stereofix/posebusters/run",
        ],
        "python": [
            "/mnt/ligandpro/data/talgat/sigmatcha-v2/.venv/bin/python",
            DEFAULT_UV_PYTHON,
        ],
        "site_packages": [
            "/mnt/ligandpro/data/talgat/sigmatcha-v2/.venv/lib/python3.12/site-packages",
        ],
    },
    "sigmatcha484k": {
        "repo": [
            "/mnt/ligandpro/data/talgat/fragmatcha-v1-icml-eval/source",
        ],
        "checkpoint": [
            "/mnt/ligandpro/data/talgat/fragmatcha-v1-icml-eval/moad_ccd_step164k/run/checkpoint-164000",
            "/mnt/ligandpro/data/talgat/fragmatcha-v1-icml-eval/moad_ccd_step164k/run",
        ],
        "python": [
            "/mnt/ligandpro/data/talgat/sigmatcha-v2/.venv/bin/python",
            DEFAULT_UV_PYTHON,
        ],
        "site_packages": [
            "/mnt/ligandpro/data/talgat/sigmatcha-v2/.venv/lib/python3.12/site-packages",
        ],
    },
}


def _parse_sdf_props(lines: list[str]) -> dict[str, str]:
    props: dict[str, str] = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith(">") and "<" in line and ">" in line:
            key = line.split("<", 1)[1].split(">", 1)[0].strip()
            vals: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "":
                vals.append(lines[i].strip())
                i += 1
            props[key] = " ".join(vals)
        else:
            i += 1
    return props


def _float_prop(props: dict[str, str], keys: tuple[str, ...], default: float) -> float:
    low_map = {k.lower(): v for k, v in props.items()}
    for k in keys:
        raw = low_map.get(k.lower())
        if raw is not None:
            try:
                return float(raw.split()[0])
            except ValueError:
                continue
    return default


def parse_v2000_sdf_heavy(
    sdf_path: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, list[int], list[list[int]]]:
    """Parse heavy-atom coordinates, bonds, and optional score tags from a V2000 SDF."""
    text = Path(sdf_path).read_text(errors="replace")
    blocks = [b for b in text.split("$$$$") if b.strip()]
    if not blocks:
        raise ValueError(f"No molecule records found in SDF: {sdf_path}")

    coords_list: list[np.ndarray] = []
    meta_list: list[dict[str, Any]] = []
    heavy_elements: list[int] | None = None
    heavy_bonds: list[list[int]] | None = None

    for idx, blk in enumerate(blocks):
        lines = blk.lstrip("\r\n").splitlines()
        counts_idx = next((j for j, ln in enumerate(lines[:12]) if "V2000" in ln), None)
        if counts_idx is None:
            continue
        counts_ln = lines[counts_idx]
        natoms = int(counts_ln[0:3].strip())
        nbonds = int(counts_ln[3:6].strip())
        atom_lines = lines[counts_idx + 1 : counts_idx + 1 + natoms]
        bond_lines = lines[counts_idx + 1 + natoms : counts_idx + 1 + natoms + nbonds]
        prop_lines = lines[counts_idx + 1 + natoms + nbonds :]
        if len(atom_lines) < natoms:
            continue

        idx_map: dict[int, int] = {}
        elems: list[int] = []
        xyz: list[list[float]] = []
        for a_i, al in enumerate(atom_lines, 1):
            el = al[31:34].strip()
            z_num = ELEM_TO_Z.get(el, ELEM_TO_Z.get(el.upper(), 0))
            if z_num > 1:
                idx_map[a_i] = len(elems)
                elems.append(z_num)
                xyz.append([float(al[0:10]), float(al[10:20]), float(al[20:30])])
        if not elems:
            continue

        bonds: list[list[int]] = []
        for bl in bond_lines:
            if len(bl) < 6:
                continue
            u = int(bl[0:3].strip())
            v = int(bl[3:6].strip())
            if u in idx_map and v in idx_map:
                bonds.append([idx_map[u], idx_map[v]])

        if heavy_elements is None:
            heavy_elements = elems
            heavy_bonds = bonds
        elif len(elems) != len(heavy_elements):
            continue

        props = _parse_sdf_props(prop_lines)
        rank_score = _float_prop(props, ("ranking_score", "rank_score", "score"), float(idx))
        cnn_score = _float_prop(props, ("cnnscore", "cnn_score", "gnina_cnn"), max(0.01, 1.0 - 0.02 * idx))
        min_aff = _float_prop(props, ("minimizedaffinity", "minimized_affinity", "vina"), -8.5 + 0.05 * idx)

        coords_list.append(np.array(xyz, dtype=np.float64))
        meta_list.append(
            {
                "ranking_score": rank_score,
                "cnn_score": cnn_score,
                "minimized_affinity": min_aff,
                "pb_passed_count": 4,
                "not_far": True,
                "no_int_clash": True,
                "no_clash": True,
                "no_vol_clash": True,
                "intramol_valid": True,
            }
        )

    if not coords_list or heavy_elements is None or heavy_bonds is None:
        raise ValueError(f"No valid V2000 heavy-atom poses parsed from SDF: {sdf_path}")

    return meta_list, np.stack(coords_list, axis=0), heavy_elements, heavy_bonds


def load_external_sdf_poses(
    lig_st,
    sdf_path: Path,
    *,
    pose_source: str = "external",
    max_poses: int = 20,
    blind: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta_list, coords_stack, heavy_elems, heavy_bonds = parse_v2000_sdf_heavy(sdf_path)
    poses, stats = filter_and_rank_matcha_poses(
        lig_st,
        meta_list,
        coords_stack,
        heavy_elems,
        heavy_bonds,
        blind=blind,
        max_poses=max_poses,
    )
    for p in poses:
        p["score"]["pose_source"] = pose_source
    return poses, stats


def resolve_external_sdf_for_inp(
    external_poses: str,
    inp_path: Path | None,
    lig_title: str = "",
) -> Path:
    raw = Path(external_poses).expanduser()
    if raw.is_file():
        return raw
    if not raw.is_dir():
        raise FileNotFoundError(f"External poses path does not exist: {raw}")

    stems: list[str] = []
    if inp_path is not None:
        stem = inp_path.stem
        stems.append(stem)
        for suffix in ("_std_opls4", "_std_opls2005", "_ext_opls4", "_ext15_opls4", "_ifd"):
            if stem.endswith(suffix):
                stems.append(stem[: -len(suffix)])
    if lig_title:
        stems.append(lig_title)

    for stem in stems:
        for pat in (f"{stem}_all.sdf", f"{stem}.sdf", f"{stem}_poses.sdf", f"{stem}_top.sdf"):
            cand = raw / pat
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Could not match an SDF pose file in {raw} for stems={stems}. Pass a direct .sdf file to --external-poses."
    )


def _resolve_existing_path(
    override: str | None,
    env_var: str,
    defaults: list[str],
    label: str,
    flag_hint: str,
) -> Path:
    cands: list[Path] = []
    for raw in (override, os.environ.get(env_var), *defaults):
        if raw:
            p = Path(raw).expanduser()
            if p not in cands:
                cands.append(p)
    for p in cands:
        if p.exists():
            return p
    searched = ", ".join(str(c) for c in cands) or "<none>"
    raise FileNotFoundError(f"Could not find {label} (searched: {searched}). Pass {flag_hint} or set {env_var}.")


def _resolve_optional_path(override: str | None, env_var: str, defaults: list[str]) -> Path | None:
    for raw in (override, os.environ.get(env_var), *defaults):
        if raw:
            p = Path(raw).expanduser()
            if p.exists():
                return p
    return None


def _run_subprocess(cmd: list[str], env: dict[str, str], cwd: Path, label: str, debug: bool) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if debug and proc.stdout:
        print(proc.stdout)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-40:])
        raise RuntimeError(f"{label} failed (rc={proc.returncode}):\n{tail}")
    return proc.stdout or ""


def _run_matcha564k_single(
    rec_pdb: Path,
    lig_sdf: Path,
    work_dir: Path,
    cfg: MatchaConfig,
    device_id: int,
    n_samples: int,
    debug: bool,
) -> Path:
    paths = DEFAULT_ENGINE_PATHS["matcha564k"]
    repo = _resolve_existing_path(cfg.engine_repo, "CUDA_IFD_MATCHA564K_REPO", paths["repo"], "matcha564k repo", "--engine-repo")
    ckpt = _resolve_existing_path(cfg.engine_checkpoint, "CUDA_IFD_MATCHA564K_CKPT", paths["checkpoint"], "matcha564k checkpoint", "--engine-checkpoint")
    py_bin = _resolve_existing_path(cfg.engine_python, "CUDA_IFD_MATCHA564K_PYTHON", paths["python"], "matcha564k python", "--engine-python")
    out_dir = work_dir / "matcha564k_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = _build_isolated_worker_env(device_id, None)
    env["PYTHONPATH"] = f"{repo}:{env.get('PYTHONPATH', '')}".rstrip(":")
    cmd = [
        str(py_bin),
        "-m", "docking.cli",
        "screen",
        "--protein", str(rec_pdb),
        "--ligands", str(lig_sdf),
        "--checkpoint", str(ckpt),
        "--output-dir", str(out_dir),
        "--num-samples", str(n_samples),
    ]
    if cfg.engine_config:
        cmd.extend(["--config", str(cfg.engine_config)])
    _run_subprocess(cmd, env, work_dir, "Matcha ch-564000", debug)
    sdfs = sorted(out_dir.rglob("*.sdf"))
    if not sdfs:
        raise RuntimeError(f"Matcha ch-564000 produced no SDF poses in {out_dir}")
    return sdfs[0]


def _run_balmus_single(
    rec_pdb: Path,
    lig_sdf: Path,
    work_dir: Path,
    cfg: MatchaConfig,
    device_id: int,
    n_samples: int,
    debug: bool,
) -> Path:
    paths = DEFAULT_ENGINE_PATHS["balmus"]
    repo = _resolve_existing_path(cfg.engine_repo, "CUDA_IFD_BALMUS_REPO", paths["repo"], "BALMUS repo", "--engine-repo")
    ckpt_base = _resolve_existing_path(cfg.engine_checkpoint, "CUDA_IFD_BALMUS_CKPT", paths["checkpoint"], "BALMUS base checkpoint", "--engine-checkpoint")
    ckpt_half = _resolve_optional_path(cfg.engine_config, "CUDA_IFD_BALMUS_CKPT_HALF", paths["checkpoint_half"])
    py_bin = _resolve_existing_path(cfg.engine_python, "CUDA_IFD_BALMUS_PYTHON", paths["python"], "BALMUS python", "--engine-python")
    site_pkg = _resolve_optional_path(None, "CUDA_IFD_BALMUS_SITE_PACKAGES", paths["site_packages"])
    out_dir = work_dir / "balmus_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = _build_isolated_worker_env(device_id, None)
    py_paths = [str(repo)]
    if site_pkg is not None:
        py_paths.append(str(site_pkg))
    env["PYTHONPATH"] = ":".join(py_paths)

    dock_script = repo / "dock_files.py"
    if not dock_script.exists():
        dock_script = repo / "src" / "dock_files.py"
    cmd = [
        str(py_bin),
        str(dock_script),
        "--protein", str(rec_pdb),
        "--ligand", str(lig_sdf),
        "--checkpoint", str(ckpt_base),
        "--output-dir", str(out_dir),
        "--num-samples", str(n_samples),
    ]
    if ckpt_half is not None:
        cmd.extend(["--checkpoint-half", str(ckpt_half)])
    _run_subprocess(cmd, env, work_dir, "BALMUS", debug)
    sdfs = sorted(out_dir.rglob("*gnina*.sdf")) or sorted(out_dir.rglob("*.sdf"))
    if not sdfs:
        raise RuntimeError(f"BALMUS produced no SDF poses in {out_dir}")
    return sdfs[0]


def _run_sigmatcha_batch(
    engine: str,
    staged_items: list[dict[str, Any]],
    work_dir: Path,
    cfg: MatchaConfig,
    device_id: int,
    n_samples: int,
    debug: bool,
) -> dict[str, tuple[list[dict[str, Any]], np.ndarray, list[int], list[list[int]]]]:
    paths = DEFAULT_ENGINE_PATHS[engine]
    tag = engine.upper()
    repo = _resolve_existing_path(cfg.engine_repo, f"CUDA_IFD_{tag}_REPO", paths["repo"], f"{engine} repo", "--engine-repo")
    ckpt = _resolve_existing_path(cfg.engine_checkpoint, f"CUDA_IFD_{tag}_CKPT", paths["checkpoint"], f"{engine} checkpoint", "--engine-checkpoint")
    py_bin = _resolve_existing_path(cfg.engine_python, f"CUDA_IFD_{tag}_PYTHON", paths["python"], f"{engine} python", "--engine-python")
    site_pkg = _resolve_optional_path(None, f"CUDA_IFD_{tag}_SITE_PACKAGES", paths["site_packages"])

    data_root = work_dir / "sig_data"
    data_root.mkdir(parents=True, exist_ok=True)
    for it in staged_items:
        uid = str(it["uid"])
        tdir = data_root / uid
        tdir.mkdir(parents=True, exist_ok=True)
        rec_dst = tdir / f"{uid}_protein.pdb"
        if not rec_dst.exists():
            try:
                os.symlink(Path(it["rec_pdb"]).resolve(), rec_dst)
            except OSError:
                shutil.copy2(it["rec_pdb"], rec_dst)
        shutil.copy2(it["lig_sdf"], tdir / f"{uid}_ligand.sdf")
    out_dir = work_dir / "sig_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    env = _build_isolated_worker_env(device_id, None)
    py_paths = [str(repo)]
    if site_pkg is not None:
        py_paths.append(str(site_pkg))
    env["PYTHONPATH"] = ":".join(py_paths)

    cmd = [
        str(py_bin),
        str(repo / "inference_eval.py"),
        "--run-dir", str(ckpt.parent if ckpt.name.startswith("checkpoint-") else ckpt),
        "--checkpoint", str(ckpt),
        "--data-dir", str(data_root),
        "--output-dir", str(out_dir),
        "--num-samples", str(n_samples),
    ]
    _run_subprocess(cmd, env, work_dir, engine, debug)

    npz_files = sorted(out_dir.rglob("poses.npz"))
    npz = np.load(str(npz_files[0]), allow_pickle=True) if npz_files else None
    sdf_by_stem = {p.stem: p for p in sorted(out_dir.rglob("*.sdf"))}

    parsed: dict[str, tuple[list[dict[str, Any]], np.ndarray, list[int], list[list[int]]]] = {}
    for it in staged_items:
        uid = str(it["uid"])
        lig_sdf = Path(it["lig_sdf"])
        sdf_match = sdf_by_stem.get(uid) or sdf_by_stem.get(f"{uid}_all") or sdf_by_stem.get(f"{uid}_poses")
        if npz is not None and (uid in npz or (len(staged_items) == 1 and len(npz.files) > 0)):
            _, _, heavy_elems, heavy_bonds = parse_v2000_sdf_heavy(lig_sdf)
            if uid in npz:
                coords_key = uid
            else:
                coords_key = next((k for k in ("coords", "poses", "target") if k in npz), list(npz.keys())[0])
            coords_stack = np.asarray(npz[coords_key], dtype=np.float64)
            if coords_stack.ndim == 2:
                coords_stack = coords_stack[None, ...]
            meta_list = [
                {
                    "ranking_score": float(i),
                    "cnn_score": max(0.01, 1.0 - 0.02 * i),
                    "minimized_affinity": -8.5 + 0.05 * i,
                    "pb_passed_count": 4,
                    "not_far": True,
                    "no_int_clash": True,
                    "no_clash": True,
                    "no_vol_clash": True,
                    "intramol_valid": True,
                }
                for i in range(coords_stack.shape[0])
            ]
            parsed[uid] = (meta_list, coords_stack, heavy_elems, heavy_bonds)
        elif sdf_match is not None:
            parsed[uid] = parse_v2000_sdf_heavy(sdf_match)
        elif len(staged_items) == 1 and sdf_by_stem:
            parsed[uid] = parse_v2000_sdf_heavy(next(iter(sdf_by_stem.values())))
        else:
            raise RuntimeError(f"{engine} produced neither poses.npz entry nor SDF for {uid} in {out_dir}")
    return parsed


def run_ml_engine_batch(
    engine: str,
    receptor_st,
    lig_items: list[dict[str, Any]],
    cfg: MatchaConfig,
    *,
    device_id: int = 0,
    max_poses_per_lig: int = 20,
    inp_path: Path | None = None,
    debug: bool = False,
) -> tuple[dict[str, tuple[list[dict[str, Any]], dict[str, Any]]], dict[str, Any]]:
    if engine == "external":
        t0 = time.perf_counter()
        results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
        if not cfg.external_poses:
            raise ValueError("--dock-engine external requires --external-poses <sdf_or_dir>")
        for item in lig_items:
            uid = str(item["uid"])
            lig_st = item["lig_st"]
            lig_title = (lig_st.title.strip() if getattr(lig_st, "title", None) else "")
            sdf_path = resolve_external_sdf_for_inp(cfg.external_poses, inp_path, lig_title)
            poses, stats = load_external_sdf_poses(
                lig_st,
                sdf_path,
                pose_source="external",
                max_poses=int(item.get("max_poses", max_poses_per_lig)),
                blind=bool(cfg.blind),
            )
            results[uid] = (poses, stats)
        return results, {
            "engine": "external",
            "wall_time_s": time.perf_counter() - t0,
            "n_ligands": len(lig_items),
            "n_samples": max_poses_per_lig,
            "blind": bool(cfg.blind),
        }

    multi_items = [{**item, "receptor_st": receptor_st, "receptor_key": "shared"} for item in lig_items]
    return run_ml_multi_receptor_batch(
        engine,
        multi_items,
        cfg,
        device_id=device_id,
        max_poses_per_lig=max_poses_per_lig,
        debug=debug,
    )


def run_ml_multi_receptor_batch(
    engine: str,
    items: list[dict[str, Any]],
    cfg: MatchaConfig,
    *,
    device_id: int = 0,
    max_poses_per_lig: int = 20,
    debug: bool = False,
) -> tuple[dict[str, tuple[list[dict[str, Any]], dict[str, Any]]], dict[str, Any]]:
    t0 = time.perf_counter()
    results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    n_samples = max(int(cfg.n_samples or 20), int(max_poses_per_lig))
    if not items:
        return results, {"engine": engine, "wall_time_s": 0.0, "n_ligands": 0, "n_receptors": 0, "n_samples": n_samples, "blind": bool(cfg.blind)}

    tmp_root = Path(tempfile.mkdtemp(prefix=f"cuda_ifd_{engine}_"))
    try:
        rec_paths: dict[str, Path] = {}
        staged: list[dict[str, Any]] = []
        for item in items:
            uid = str(item["uid"])
            rec_st = item["receptor_st"]
            rec_key = str(item.get("receptor_key", f"rec_{id(rec_st)}"))
            if rec_key not in rec_paths:
                rec_pdb = tmp_root / f"receptor_{len(rec_paths):04d}.pdb"
                _export_receptor_pdb(rec_st, rec_pdb)
                rec_paths[rec_key] = rec_pdb
            lig_st = item["lig_st"]
            work_dir = tmp_root / uid
            work_dir.mkdir(parents=True, exist_ok=True)
            lig_sdf = work_dir / f"{uid}.sdf"
            _export_ligand_heavy_sdf(lig_st, lig_sdf)
            staged.append(
                {
                    "uid": uid,
                    "rec_pdb": rec_paths[rec_key],
                    "lig_sdf": lig_sdf,
                    "work_dir": work_dir,
                    "lig_st": lig_st,
                    "max_poses": int(item.get("max_poses", max_poses_per_lig)),
                }
            )

        if engine in ("sigmatcha", "sigmatcha484k"):
            parsed_map = _run_sigmatcha_batch(engine, staged, tmp_root, cfg, device_id, n_samples, debug)
            for st in staged:
                uid = st["uid"]
                meta_list, coords_stack, heavy_elems, heavy_bonds = parsed_map[uid]
                poses, stats = filter_and_rank_matcha_poses(
                    st["lig_st"],
                    meta_list,
                    coords_stack,
                    heavy_elems,
                    heavy_bonds,
                    blind=bool(cfg.blind),
                    max_poses=st["max_poses"],
                )
                for p in poses:
                    p["score"]["pose_source"] = engine
                results[uid] = (poses, stats)
        else:
            for st in staged:
                uid = st["uid"]
                if engine == "matcha564k":
                    out_sdf = _run_matcha564k_single(st["rec_pdb"], st["lig_sdf"], st["work_dir"], cfg, device_id, n_samples, debug)
                    poses, stats = load_external_sdf_poses(st["lig_st"], out_sdf, pose_source=engine, max_poses=st["max_poses"], blind=bool(cfg.blind))
                elif engine == "balmus":
                    out_sdf = _run_balmus_single(st["rec_pdb"], st["lig_sdf"], st["work_dir"], cfg, device_id, n_samples, debug)
                    poses, stats = load_external_sdf_poses(st["lig_st"], out_sdf, pose_source=engine, max_poses=st["max_poses"], blind=bool(cfg.blind))
                else:
                    raise ValueError(f"Unsupported ML engine: {engine!r}")
                results[uid] = (poses, stats)

        return results, {
            "engine": engine,
            "wall_time_s": time.perf_counter() - t0,
            "n_ligands": len(items),
            "n_receptors": len(rec_paths),
            "n_samples": n_samples,
            "blind": bool(cfg.blind),
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
