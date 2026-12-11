"""Strong Matcha 2.0.0 + GNINA pose-generator engine for CUDA-IFD (matcha and hybrid modes)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_MATCHA_SEARCH_DIRS = (
    "/mnt/ligandpro/soft/drug_design/matcha",
    "/home/nikolenko/work/Projects/Matcha",
)

DEFAULT_GNINA_CANDIDATES = (
    "/mnt/ligandpro/soft/drug_design/matcha/bin/gnina",
    "/mnt/ligandpro/soft/gnina/1.3.3/gnina",
)

HYBRID_RMSD_DEDUP = 0.75
HYBRID_MATCHA_FRACTION = 0.5
MATCHA_RMSD_DEDUP = 0.6


@dataclass
class MatchaConfig:
    engine: str | None = None
    matcha_dir: str | None = None
    n_samples: int | None = None
    blind: bool | None = None
    scorer: str | None = None
    gnina_workers: int | None = None
    run_filters: bool | None = None
    external_poses: str | None = None
    engine_repo: str | None = None
    engine_checkpoint: str | None = None
    engine_config: str | None = None
    engine_python: str | None = None
    engine_cache: str | None = None
    stage3_mode: str | None = None

    def normalized_engine(self) -> str:
        raw = self.engine
        if not raw and self.external_poses:
            raw = "external"
        eng = (raw or "grid").strip().lower()
        valid = ("grid", "glide", "matcha", "hybrid", "matcha564k", "balmus", "sigmatcha", "sigmatcha484k", "external")
        if eng not in valid:
            raise ValueError(f"Unsupported docking engine: {self.engine!r} (expected {', '.join(valid)})")
        return eng


@dataclass
class MatchaRuntime:
    python_bin: Path
    checkpoints_dir: Path
    gnina_bin: Path | None
    matcha_repo: Path | None
    hf_home: Path | None
    cache_dir: Path


def parse_matcha_config_from_spec(spec: Any, cli_override: MatchaConfig | None = None) -> MatchaConfig:
    cfg = MatchaConfig()
    opts: dict[str, str] = {}
    if getattr(spec, "options", None):
        opts.update({k.upper(): v for k, v in spec.options.items()})
    for stg in getattr(spec, "stages", []) or []:
        if getattr(stg, "kind", "") in ("INITIAL_DOCKING", "GLIDE_DOCKING2", "COVALENT_DOCKING"):
            for k, v in stg.params.items():
                ku = k.upper()
                if ku in (
                    "DOCKING_ENGINE",
                    "MATCHA_DIR",
                    "MATCHA_SAMPLES",
                    "MATCHA_BLIND",
                    "MATCHA_SCORER",
                    "MATCHA_GNINA_WORKERS",
                    "MATCHA_FILTERS",
                ):
                    opts.setdefault(ku, v)
                if ku in ("EXTERNAL_POSES", "STAGE3_MODE"):
                    opts.setdefault(ku, v)

    if "DOCKING_ENGINE" in opts:
        cfg.engine = opts["DOCKING_ENGINE"].strip().lower()
    if "MATCHA_DIR" in opts:
        cfg.matcha_dir = opts["MATCHA_DIR"].strip()
    if "MATCHA_SAMPLES" in opts:
        cfg.n_samples = max(1, int(opts["MATCHA_SAMPLES"]))
    if "MATCHA_BLIND" in opts:
        cfg.blind = opts["MATCHA_BLIND"].strip().lower() in ("yes", "true", "1")
    if "MATCHA_SCORER" in opts:
        cfg.scorer = opts["MATCHA_SCORER"].strip().lower()
    if "MATCHA_GNINA_WORKERS" in opts:
        cfg.gnina_workers = max(1, int(opts["MATCHA_GNINA_WORKERS"]))
    if "MATCHA_FILTERS" in opts:
        cfg.run_filters = opts["MATCHA_FILTERS"].strip().lower() in ("yes", "true", "1")
    if "EXTERNAL_POSES" in opts:
        cfg.external_poses = opts["EXTERNAL_POSES"].strip()
    if "STAGE3_MODE" in opts:
        cfg.stage3_mode = opts["STAGE3_MODE"].strip().lower()

    if cli_override is not None:
        if cli_override.engine is not None:
            cfg.engine = cli_override.engine
        if cli_override.matcha_dir is not None:
            cfg.matcha_dir = cli_override.matcha_dir
        if cli_override.n_samples is not None:
            cfg.n_samples = cli_override.n_samples
        if cli_override.blind is not None:
            cfg.blind = cli_override.blind
        if cli_override.scorer is not None:
            cfg.scorer = cli_override.scorer
        if cli_override.gnina_workers is not None:
            cfg.gnina_workers = cli_override.gnina_workers
        if cli_override.run_filters is not None:
            cfg.run_filters = cli_override.run_filters
        if cli_override.external_poses is not None:
            cfg.external_poses = cli_override.external_poses
        if cli_override.engine_repo is not None:
            cfg.engine_repo = cli_override.engine_repo
        if cli_override.engine_checkpoint is not None:
            cfg.engine_checkpoint = cli_override.engine_checkpoint
        if cli_override.engine_config is not None:
            cfg.engine_config = cli_override.engine_config
        if cli_override.engine_python is not None:
            cfg.engine_python = cli_override.engine_python
        if cli_override.engine_cache is not None:
            cfg.engine_cache = cli_override.engine_cache
        if cli_override.stage3_mode is not None:
            cfg.stage3_mode = cli_override.stage3_mode

    cfg.engine = cfg.normalized_engine()
    cfg.n_samples = 20 if cfg.n_samples is None else max(1, int(cfg.n_samples))
    cfg.blind = False if cfg.blind is None else bool(cfg.blind)
    scorer_val = (cfg.scorer or "gnina_fast").strip().lower()
    if scorer_val not in ("gnina_fast", "gnina", "none"):
        raise ValueError(f"Unsupported Matcha scorer: {cfg.scorer!r} (expected gnina_fast|gnina|none)")
    cfg.scorer = scorer_val
    cfg.gnina_workers = 8 if cfg.gnina_workers is None else max(1, int(cfg.gnina_workers))
    cfg.run_filters = False if cfg.run_filters is None else bool(cfg.run_filters)
    return cfg


def resolve_matcha_runtime(cfg: MatchaConfig) -> MatchaRuntime:
    candidates: list[Path] = []
    for raw in (cfg.matcha_dir, os.environ.get("CUDA_IFD_MATCHA_DIR"), *DEFAULT_MATCHA_SEARCH_DIRS):
        if raw:
            p = Path(raw).expanduser()
            if p not in candidates:
                candidates.append(p)

    python_bin: Path | None = None
    for base in candidates:
        for rel in ("venv/bin/python", ".venv/bin/python", "bin/python"):
            p = base / rel
            if p.exists():
                python_bin = p
                break
        if python_bin is not None:
            break
    if python_bin is None:
        searched = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Could not find Matcha 2.0.0 Python venv (searched: {searched}). Pass --matcha-dir <path>."
        )

    checkpoints_dir: Path | None = None
    for base in candidates:
        c = base / "checkpoints"
        if (c / "matcha_pipeline" / "stage1" / "model.safetensors").exists():
            checkpoints_dir = c
            break
    if checkpoints_dir is None:
        searched = ", ".join(str(c / "checkpoints") for c in candidates)
        raise FileNotFoundError(
            f"Could not find Matcha 2.0.0 checkpoints (matcha_pipeline/stage1) in: {searched}."
        )

    gnina_bin: Path | None = None
    gnina_candidates = [base / "bin" / "gnina" for base in candidates]
    gnina_candidates.extend(Path(p) for p in DEFAULT_GNINA_CANDIDATES)
    which_gnina = shutil.which("gnina")
    if which_gnina:
        gnina_candidates.append(Path(which_gnina))
    for g in gnina_candidates:
        if g.exists():
            gnina_bin = g
            break
    scorer_mode = (cfg.scorer or "gnina_fast").strip().lower()
    if gnina_bin is None and scorer_mode != "none":
        raise FileNotFoundError(
            "Could not find GNINA binary required for Matcha 2.0.0 scoring. "
            "Expected /mnt/ligandpro/soft/drug_design/matcha/bin/gnina."
        )

    matcha_repo: Path | None = None
    for base in candidates:
        for sub in (base / "src", base):
            if (sub / "matcha" / "scoring" / "gnina_scorer.py").exists():
                matcha_repo = sub
                break
        if matcha_repo is not None:
            break

    hf_home: Path | None = None
    for base in candidates:
        h = base / "hf"
        if (h / "hub" / "models--facebook--esm2_t12_35M_UR50D").exists():
            hf_home = h
            break
    if hf_home is None and os.environ.get("HF_HOME"):
        h = Path(os.environ["HF_HOME"]).expanduser()
        if h.exists():
            hf_home = h

    cache_raw = os.environ.get("CUDA_IFD_MATCHA_CACHE")
    cache_dir = Path(cache_raw).expanduser() if cache_raw else (Path.home() / ".cache" / "cuda-ifd" / "matcha_esm")

    return MatchaRuntime(
        python_bin=python_bin,
        checkpoints_dir=checkpoints_dir,
        gnina_bin=gnina_bin,
        matcha_repo=matcha_repo,
        hf_home=hf_home,
        cache_dir=cache_dir,
    )


def _heavy_graph_from_maestro(lig_st) -> tuple[list[int], list[int], list[set[int]]]:
    heavy_0: list[int] = []
    elements: list[int] = []
    idx_to_pos: dict[int, int] = {}
    for atom in lig_st.atom:
        if atom.atomic_number > 1:
            idx_to_pos[atom.index] = len(heavy_0)
            heavy_0.append(atom.index - 1)
            elements.append(int(atom.atomic_number))

    adj: list[set[int]] = [set() for _ in range(len(heavy_0))]
    for atom in lig_st.atom:
        u = idx_to_pos.get(atom.index)
        if u is None:
            continue
        for nb in atom.bonded_atoms:
            v = idx_to_pos.get(nb.index)
            if v is not None and v != u:
                adj[u].add(v)
    return heavy_0, elements, adj


def _find_heavy_atom_mapping(
    target_elems: list[int],
    target_adj: list[set[int]],
    src_elems: list[int],
    src_bonds: list[list[Any]],
) -> list[int]:
    n = len(target_elems)
    if len(src_elems) != n:
        raise ValueError(f"Heavy-atom count mismatch: Maestro has {n}, Matcha returned {len(src_elems)}")

    src_adj: list[set[int]] = [set() for _ in range(n)]
    for bond in src_bonds:
        a, b = int(bond[0]), int(bond[1])
        if 0 <= a < n and 0 <= b < n and a != b:
            src_adj[a].add(b)
            src_adj[b].add(a)

    if target_elems == src_elems and all(target_adj[i] == src_adj[i] for i in range(n)):
        return list(range(n))

    def _sig(elems: list[int], adj: list[set[int]], i: int) -> tuple[int, int, tuple[int, ...]]:
        return (elems[i], len(adj[i]), tuple(sorted(elems[nb] for nb in adj[i])))

    t_sigs = [_sig(target_elems, target_adj, i) for i in range(n)]
    s_sigs = [_sig(src_elems, src_adj, i) for i in range(n)]

    candidates: list[list[int]] = []
    for i in range(n):
        cands = [j for j in range(n) if s_sigs[j] == t_sigs[i]]
        if not cands:
            cands = [j for j in range(n) if src_elems[j] == target_elems[i] and len(src_adj[j]) == len(target_adj[i])]
        if not cands:
            raise ValueError(f"No isomorphic heavy-atom candidate for target atom {i} (Z={target_elems[i]})")
        candidates.append(cands)

    order = sorted(range(n), key=lambda i: (len(candidates[i]), -len(target_adj[i]), i))
    mapping = [-1] * n
    used = [False] * n
    steps = [0]

    def _backtrack(pos: int) -> bool:
        if pos == n:
            return True
        steps[0] += 1
        if steps[0] > 200_000:
            return False
        u = order[pos]
        for v in candidates[u]:
            if used[v]:
                continue
            ok = True
            for nb_u in target_adj[u]:
                mv = mapping[nb_u]
                if mv != -1 and mv not in src_adj[v]:
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = v
            used[v] = True
            if _backtrack(pos + 1):
                return True
            mapping[u] = -1
            used[v] = False
        return False

    if not _backtrack(0):
        if target_elems == src_elems:
            return list(range(n))
        raise ValueError("Could not find heavy-atom graph isomorphism between Matcha pose and Maestro ligand")
    return mapping


def _proper_rotation_from_vectors(src_vecs: np.ndarray, dst_vecs: np.ndarray) -> np.ndarray:
    if len(src_vecs) == 0:
        return np.eye(3, dtype=np.float64)

    src_n = np.linalg.norm(src_vecs, axis=1, keepdims=True)
    dst_n = np.linalg.norm(dst_vecs, axis=1, keepdims=True)
    valid = (src_n[:, 0] > 1e-6) & (dst_n[:, 0] > 1e-6)
    src_u = src_vecs[valid] / src_n[valid]
    dst_u = dst_vecs[valid] / dst_n[valid]
    if len(src_u) == 0:
        return np.eye(3, dtype=np.float64)

    if len(src_u) == 1:
        a = src_u[0]
        b = dst_u[0]
        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        if dot > 1.0 - 1e-8:
            return np.eye(3, dtype=np.float64)
        if dot < -1.0 + 1e-8:
            ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(a, ref)
            axis /= np.linalg.norm(axis)
            return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
        v = np.cross(a, b)
        s = float(np.linalg.norm(v))
        vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))

    H = src_u.T @ dst_u
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R


def transfer_heavy_coords_to_maestro(
    lig_st,
    heavy_coords: np.ndarray,
    heavy_elements: list[int],
    heavy_bonds: list[list[Any]],
) -> np.ndarray:
    heavy_coords = np.asarray(heavy_coords, dtype=np.float64)
    orig_xyz = np.asarray(lig_st.getXYZ(), dtype=np.float64)
    new_xyz = orig_xyz.copy()

    heavy_0, target_elems, target_adj = _heavy_graph_from_maestro(lig_st)
    mapping = _find_heavy_atom_mapping(target_elems, target_adj, heavy_elements, heavy_bonds)

    for target_pos, lig_idx0 in enumerate(heavy_0):
        new_xyz[lig_idx0] = heavy_coords[mapping[target_pos]]

    h_by_parent: dict[int, list[int]] = {}
    heavy_neighbors_0: dict[int, list[int]] = {i0: [] for i0 in heavy_0}
    for atom in lig_st.atom:
        idx0 = atom.index - 1
        if atom.atomic_number > 1:
            heavy_neighbors_0[idx0] = [nb.index - 1 for nb in atom.bonded_atoms if nb.atomic_number > 1]
        else:
            parents = [nb.index - 1 for nb in atom.bonded_atoms if nb.atomic_number > 1]
            if parents:
                h_by_parent.setdefault(parents[0], []).append(idx0)

    for parent0, h_indices in h_by_parent.items():
        nbs = list(heavy_neighbors_0.get(parent0, []))
        ref_atoms = list(nbs)
        if len(nbs) == 1:
            nb0 = nbs[0]
            for nb2 in heavy_neighbors_0.get(nb0, []):
                if nb2 != parent0:
                    ref_atoms.append(nb2)

        if ref_atoms:
            src_vecs = orig_xyz[ref_atoms] - orig_xyz[parent0]
            dst_vecs = new_xyz[ref_atoms] - new_xyz[parent0]
            R = _proper_rotation_from_vectors(src_vecs, dst_vecs)
        else:
            R = np.eye(3, dtype=np.float64)

        for h0 in h_indices:
            rel = orig_xyz[h0] - orig_xyz[parent0]
            new_xyz[h0] = new_xyz[parent0] + (R @ rel)

    return new_xyz


def _heavy_rmsd(coords_a: np.ndarray, coords_b: np.ndarray, heavy_mask: np.ndarray) -> float:
    diff = coords_a[heavy_mask] - coords_b[heavy_mask]
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def filter_and_rank_matcha_poses(
    lig_st,
    samples_meta: list[dict[str, Any]],
    heavy_coords_stack: np.ndarray,
    heavy_elements: list[int],
    heavy_bonds: list[list[Any]],
    *,
    blind: bool = False,
    max_poses: int = 20,
    rmsd_dedup: float = MATCHA_RMSD_DEDUP,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    heavy_mask = np.array([a.atomic_number > 1 for a in lig_st.atom], dtype=bool)
    n_raw = len(samples_meta)
    if n_raw == 0:
        return [], {"n_raw": 0, "n_kept": 0, "n_pb4": 0, "best_score": float("inf"), "best_cnn": 0.0}

    scored: list[tuple[tuple[float, ...], dict[str, Any]]] = []
    n_pb4 = 0

    for idx, meta in enumerate(samples_meta):
        hc = heavy_coords_stack[idx]
        if not np.all(np.isfinite(hc)):
            continue
        rank_score = float(meta.get("ranking_score", float("inf")))
        cnn_score = float(meta.get("cnn_score", 0.0))
        min_aff = float(meta.get("minimized_affinity", 0.0))
        pb_count = int(meta.get("pb_passed_count", 0))
        not_far = bool(meta.get("not_far", True))
        no_int_clash = bool(meta.get("no_int_clash", True))
        no_clash = bool(meta.get("no_clash", True))
        no_vol_clash = bool(meta.get("no_vol_clash", True))
        buried_frac = float(meta.get("buried_frac", 0.0))
        intramol_ok = bool(meta.get("intramol_valid", True))

        if pb_count == 4:
            n_pb4 += 1

        try:
            full_xyz = transfer_heavy_coords_to_maestro(lig_st, hc, heavy_elements, heavy_bonds)
        except Exception:
            continue

        in_pocket_ok = True if blind else not_far
        if intramol_ok and no_int_clash and in_pocket_ok:
            tier = 0
        elif intramol_ok and no_int_clash:
            tier = 1
        else:
            tier = 2

        rank_val = rank_score - 0.5 * pb_count
        proxy_gscore = float(np.clip(min_aff if min_aff != 0.0 else (-8.0 + 0.2 * rank_score), -20.0, 10.0))

        pose_dict = {
            "coords": full_xyz,
            "score": {
                "gscore": proxy_gscore,
                "evdw": 0.0,
                "ecoul": 0.0,
                "hbond": 0.0,
                "lipo": 0.0,
                "emodel": rank_score,
                "matcha_score": rank_score,
                "matcha_cnn_score": cnn_score,
                "matcha_pb_count": pb_count,
                "matcha_no_int_clash": no_int_clash,
                "matcha_no_clash": no_clash,
                "matcha_no_vol_clash": no_vol_clash,
                "matcha_buried_frac": buried_frac,
                "pose_source": "matcha",
            },
        }
        scored.append(((float(tier), float(rank_val), float(rank_score), float(idx)), pose_dict))

    scored.sort(key=lambda x: x[0])
    preferred = [p for key, p in scored if key[0] == 0.0]
    pool = preferred if preferred else [p for _, p in scored]

    kept: list[dict[str, Any]] = []
    for p in pool:
        if rmsd_dedup > 0.0 and kept:
            if any(_heavy_rmsd(p["coords"], k["coords"], heavy_mask) < rmsd_dedup for k in kept):
                continue
        kept.append(p)
        if len(kept) >= max_poses:
            break

    best_score = min((p["score"]["matcha_score"] for p in kept), default=float("inf"))
    best_cnn = max((p["score"]["matcha_cnn_score"] for p in kept), default=0.0)
    return kept, {
        "n_raw": n_raw,
        "n_kept": len(kept),
        "n_pb4": n_pb4,
        "best_score": best_score,
        "best_cnn": best_cnn,
    }


def merge_hybrid_pose_pools(
    matcha_poses: list[dict[str, Any]],
    grid_poses: list[dict[str, Any]],
    lig_st,
    *,
    max_poses: int = 20,
    rmsd_dedup: float = HYBRID_RMSD_DEDUP,
    matcha_fraction: float = HYBRID_MATCHA_FRACTION,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    heavy_mask = np.array([a.atomic_number > 1 for a in lig_st.atom], dtype=bool)
    frac = min(max(float(matcha_fraction), 0.0), 1.0)
    target_matcha = int(round(max_poses * frac))
    target_grid = max_poses - target_matcha

    m_list = [{**p, "score": {**p.get("score", {}), "pose_source": "matcha"}} for p in matcha_poses]
    g_list = [{**p, "score": {**p.get("score", {}), "pose_source": "grid"}} for p in grid_poses]

    merged: list[dict[str, Any]] = []
    m_kept = 0
    g_kept = 0
    mi = 0
    gi = 0

    def _try_add(pose: dict[str, Any]) -> bool:
        if rmsd_dedup > 0.0 and merged:
            if any(_heavy_rmsd(pose["coords"], k["coords"], heavy_mask) < rmsd_dedup for k in merged):
                return False
        merged.append(pose)
        return True

    while len(merged) < max_poses and (mi < len(m_list) or gi < len(g_list)):
        progressed = False
        if m_kept < target_matcha and mi < len(m_list):
            if _try_add(m_list[mi]):
                m_kept += 1
            mi += 1
            progressed = True
        if len(merged) >= max_poses:
            break
        if g_kept < target_grid and gi < len(g_list):
            if _try_add(g_list[gi]):
                g_kept += 1
            gi += 1
            progressed = True
        if not progressed:
            break

    while len(merged) < max_poses and (mi < len(m_list) or gi < len(g_list)):
        if mi < len(m_list):
            if _try_add(m_list[mi]):
                m_kept += 1
            mi += 1
        if len(merged) >= max_poses:
            break
        if gi < len(g_list):
            if _try_add(g_list[gi]):
                g_kept += 1
            gi += 1

    return merged, {"matcha_kept": m_kept, "grid_kept": g_kept, "total": len(merged)}


def _export_receptor_pdb(receptor_st, dest_pdb: Path) -> None:
    from schrodinger import structure

    with structure.StructureWriter(str(dest_pdb)) as writer:
        writer.append(receptor_st)


def _export_ligand_heavy_sdf(lig_st, dest_sdf: Path) -> None:
    from schrodinger import structure

    heavy_indices = [a.index for a in lig_st.atom if a.atomic_number > 1]
    if not heavy_indices:
        raise ValueError("Ligand has no heavy atoms to export for Matcha")
    heavy_st = lig_st.extract(heavy_indices)
    with structure.StructureWriter(str(dest_sdf)) as writer:
        writer.append(heavy_st)


def _resolve_cuda_visible_device(device_id: int) -> str:
    existing = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if existing:
        devs = [d.strip() for d in existing.split(",") if d.strip()]
        if 0 <= device_id < len(devs):
            return devs[device_id]
        if devs:
            return devs[0]
    return str(device_id)


def _build_isolated_worker_env(device_id: int, hf_home: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    for k in (
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONNOUSERSITE",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "SCHRODINGER_PYTHONPATH",
    ):
        env.pop(k, None)

    ld_path = env.get("LD_LIBRARY_PATH", "")
    if ld_path:
        cleaned = [p for p in ld_path.split(":") if p and "schrodinger" not in p.lower()]
        if cleaned:
            env["LD_LIBRARY_PATH"] = ":".join(cleaned)
        else:
            env.pop("LD_LIBRARY_PATH", None)

    env["CUDA_VISIBLE_DEVICES"] = _resolve_cuda_visible_device(device_id)
    if hf_home is not None:
        env["HF_HOME"] = str(hf_home)
    env.setdefault("PYTHONWARNINGS", "ignore")
    return env


def run_matcha_batch(
    receptor_st,
    lig_items: list[dict[str, Any]],
    cfg: MatchaConfig,
    *,
    device_id: int = 0,
    max_poses_per_lig: int = 20,
    debug: bool = False,
) -> tuple[dict[str, tuple[list[dict[str, Any]], dict[str, Any]]], dict[str, Any]]:
    multi_items = [{**item, "receptor_st": receptor_st, "receptor_key": "shared"} for item in lig_items]
    return run_matcha_multi_receptor_batch(
        multi_items,
        cfg,
        device_id=device_id,
        max_poses_per_lig=max_poses_per_lig,
        debug=debug,
    )


def run_matcha_multi_receptor_batch(
    items: list[dict[str, Any]],
    cfg: MatchaConfig,
    *,
    device_id: int = 0,
    max_poses_per_lig: int = 20,
    debug: bool = False,
) -> tuple[dict[str, tuple[list[dict[str, Any]], dict[str, Any]]], dict[str, Any]]:
    if not items:
        return {}, {"esm_cache_hit": False, "n_ligands": 0, "n_receptors": 0, "wall_time_s": 0.0}

    runtime = resolve_matcha_runtime(cfg)
    worker_script = Path(__file__).resolve().with_name("matcha_worker.py")
    if not worker_script.exists():
        raise FileNotFoundError(f"Matcha worker script not found: {worker_script}")

    t0 = time.perf_counter()
    tmp_root = Path(tempfile.mkdtemp(prefix="cuda_ifd_matcha_"))
    try:
        rec_paths: dict[str, Path] = {}
        first_rec_pdb: Path | None = None

        lig_entries = []
        lig_map: dict[str, dict[str, Any]] = {}
        for item in items:
            uid = str(item["uid"])
            rec_st = item["receptor_st"]
            rec_key = str(item.get("receptor_key", f"rec_{id(rec_st)}"))
            if rec_key not in rec_paths:
                rec_pdb = tmp_root / f"receptor_{len(rec_paths):04d}.pdb"
                _export_receptor_pdb(rec_st, rec_pdb)
                rec_paths[rec_key] = rec_pdb
                if first_rec_pdb is None:
                    first_rec_pdb = rec_pdb
            lig_st = item["lig_st"]
            sdf_path = tmp_root / f"{uid}.sdf"
            _export_ligand_heavy_sdf(lig_st, sdf_path)
            center = item.get("box_center")
            center_list = [float(x) for x in center] if (center is not None and not cfg.blind) else None
            lig_entries.append(
                {
                    "uid": uid,
                    "receptor_pdb": str(rec_paths[rec_key]),
                    "sdf_path": str(sdf_path),
                    "box_center": center_list,
                }
            )
            lig_map[uid] = item

        n_samples = max(int(cfg.n_samples or 20), int(max_poses_per_lig))
        scorer_mode = (cfg.scorer or "gnina_fast").strip().lower()
        gnina_workers = max(1, int(cfg.gnina_workers or 8))
        run_filters = bool(cfg.run_filters)
        out_json = tmp_root / "matcha_output.json"
        out_npz = tmp_root / "matcha_coords.npz"
        spec_json = tmp_root / "matcha_spec.json"
        spec_payload = {
            "receptor_pdb": str(first_rec_pdb),
            "checkpoints_dir": str(runtime.checkpoints_dir),
            "gnina_bin": str(runtime.gnina_bin) if runtime.gnina_bin else None,
            "matcha_repo": str(runtime.matcha_repo) if runtime.matcha_repo else None,
            "hf_home": str(runtime.hf_home) if runtime.hf_home else None,
            "cache_dir": str(runtime.cache_dir),
            "work_dir": str(tmp_root / "work"),
            "out_json": str(out_json),
            "out_npz": str(out_npz),
            "run_name": "cuda_ifd_matcha",
            "n_samples": n_samples,
            "blind": bool(cfg.blind),
            "scorer": scorer_mode,
            "gnina_workers": gnina_workers,
            "run_filters": run_filters,
            "ligands": lig_entries,
        }
        spec_json.write_text(json.dumps(spec_payload, indent=2))

        env = _build_isolated_worker_env(device_id, runtime.hf_home)
        cmd = [str(runtime.python_bin), str(worker_script), "--spec", str(spec_json)]
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_json.exists() or not out_npz.exists():
            tail = "\n".join((proc.stdout or "").splitlines()[-40:])
            raise RuntimeError(
                f"Matcha 2.0.0 worker failed (rc={proc.returncode}) using {runtime.python_bin}:\n{tail}"
            )
        if debug and proc.stdout:
            print(proc.stdout)

        payload = json.loads(out_json.read_text())
        npz = np.load(str(out_npz))

        results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
        for uid, item in lig_map.items():
            ldata = payload.get("ligands", {}).get(uid, {})
            samples_meta = ldata.get("samples", [])
            if uid not in npz or not samples_meta:
                results[uid] = ([], {"n_raw": 0, "n_kept": 0, "n_pb4": 0, "best_score": float("inf"), "best_cnn": 0.0})
                continue
            poses, stats = filter_and_rank_matcha_poses(
                item["lig_st"],
                samples_meta,
                npz[uid],
                ldata["heavy_elements"],
                ldata["heavy_bonds"],
                blind=bool(payload.get("blind", cfg.blind)),
                max_poses=int(item.get("max_poses", max_poses_per_lig)),
            )
            results[uid] = (poses, stats)

        batch_meta = {
            "esm_cache_hit": bool(payload.get("esm_cache_hit", False)),
            "esm_time_s": float(payload.get("esm_time_s", 0.0)),
            "inference_time_s": float(payload.get("inference_time_s", 0.0)),
            "gnina_time_s": float(payload.get("gnina_time_s", 0.0)),
            "filter_time_s": float(payload.get("filter_time_s", 0.0)),
            "worker_total_s": float(payload.get("total_time_s", 0.0)),
            "wall_time_s": time.perf_counter() - t0,
            "blind": bool(payload.get("blind", cfg.blind)),
            "n_samples": n_samples,
            "n_ligands": len(items),
            "n_receptors": len(rec_paths),
            "scorer": scorer_mode,
            "run_filters": run_filters,
        }
        return results, batch_meta
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
