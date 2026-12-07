"""Pluggable Matcha pose-generator engine for CUDA-IFD (matcha and hybrid modes).

Keeps Matcha isolated inside its own PyTorch/CUDA virtual environment while
exposing a clean batch pose-generation contract to the CUDA-IFD orchestrator:
  1. Exports the intact prepared apo receptor (PDB) and all batch ligands (SDF).
  2. Launches matcha_worker.py once per target batch with persistent ESM-2 caching.
  3. Transfers Matcha heavy-atom coordinates back onto the exact prepared Maestro
     ligand topology (preserving formal charges, protonation states, bond orders,
     and stereo) and reconstructs attached hydrogens in local rigid frames.
  4. Applies IFD-adapted filtering (strict intramolecular geometry, relaxed
     intermolecular side-chain clashes) and optional hybrid pool merging with
     GPU grid-docking poses before GPU PRIME_REFINEMENT.
"""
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
    "/mnt/ligandpro/nikolenko/matcha",
    "/home/nikolenko/work/Projects/Matcha",
)


@dataclass
class MatchaConfig:
    engine: str | None = None  # grid | matcha | hybrid
    matcha_dir: str | None = None
    matcha_python: str | None = None
    checkpoints_dir: str | None = None
    hf_home: str | None = None
    cache_dir: str | None = None
    n_samples: int | None = None
    clash_policy: str | None = None  # relaxed | strict | none
    blind: bool | None = None
    docking_batch_limit: int | None = None
    scoring_batch_size: int | None = None
    rmsd_dedup: float | None = None
    hybrid_rmsd_dedup: float | None = None
    hybrid_matcha_fraction: float | None = None
    keep_workdir: bool = False

    def normalized_engine(self) -> str:
        eng = (self.engine or "grid").strip().lower()
        if eng not in ("grid", "matcha", "hybrid"):
            raise ValueError(f"Unsupported docking engine: {self.engine!r} (expected grid, matcha, or hybrid)")
        return eng

    def normalized_clash_policy(self) -> str:
        pol = (self.clash_policy or "relaxed").strip().lower()
        if pol not in ("relaxed", "strict", "none"):
            raise ValueError(
                f"Unsupported Matcha clash policy: {self.clash_policy!r} (expected relaxed, strict, or none)"
            )
        return pol


@dataclass
class MatchaRuntime:
    python_bin: Path
    checkpoints_dir: Path
    matcha_repo: Path | None
    hf_home: Path | None
    cache_dir: Path


def parse_matcha_config_from_spec(spec: Any, cli_override: MatchaConfig | None = None) -> MatchaConfig:
    """Merge .inp directives with explicit CLI overrides (CLI takes precedence)."""
    cfg = MatchaConfig()
    opts: dict[str, str] = {}
    if getattr(spec, "options", None):
        opts.update({k.upper(): v for k, v in spec.options.items()})
    for stg in getattr(spec, "stages", []) or []:
        if getattr(stg, "kind", "") in ("INITIAL_DOCKING", "GLIDE_DOCKING2", "COVALENT_DOCKING"):
            for k, v in stg.params.items():
                ku = k.upper()
                if ku.startswith("MATCHA_") or ku.startswith("HYBRID_") or ku == "DOCKING_ENGINE":
                    opts.setdefault(ku, v)

    if "DOCKING_ENGINE" in opts:
        cfg.engine = opts["DOCKING_ENGINE"].strip().lower()
    if "MATCHA_DIR" in opts:
        cfg.matcha_dir = opts["MATCHA_DIR"].strip()
    if "MATCHA_PYTHON" in opts:
        cfg.matcha_python = opts["MATCHA_PYTHON"].strip()
    if "MATCHA_CHECKPOINTS" in opts:
        cfg.checkpoints_dir = opts["MATCHA_CHECKPOINTS"].strip()
    if "MATCHA_CACHE_DIR" in opts:
        cfg.cache_dir = opts["MATCHA_CACHE_DIR"].strip()
    if "MATCHA_SAMPLES" in opts:
        cfg.n_samples = max(1, int(opts["MATCHA_SAMPLES"]))
    if "MATCHA_CLASH_POLICY" in opts:
        cfg.clash_policy = opts["MATCHA_CLASH_POLICY"].strip().lower()
    if "MATCHA_BLIND" in opts:
        cfg.blind = opts["MATCHA_BLIND"].strip().lower() in ("yes", "true", "1")
    if "HYBRID_RMSD_DEDUP" in opts:
        cfg.hybrid_rmsd_dedup = float(opts["HYBRID_RMSD_DEDUP"])
    if "HYBRID_MATCHA_FRACTION" in opts:
        cfg.hybrid_matcha_fraction = float(opts["HYBRID_MATCHA_FRACTION"])

    if cli_override is not None:
        if cli_override.engine is not None:
            cfg.engine = cli_override.engine
        if cli_override.matcha_dir is not None:
            cfg.matcha_dir = cli_override.matcha_dir
        if cli_override.matcha_python is not None:
            cfg.matcha_python = cli_override.matcha_python
        if cli_override.checkpoints_dir is not None:
            cfg.checkpoints_dir = cli_override.checkpoints_dir
        if cli_override.hf_home is not None:
            cfg.hf_home = cli_override.hf_home
        if cli_override.cache_dir is not None:
            cfg.cache_dir = cli_override.cache_dir
        if cli_override.n_samples is not None:
            cfg.n_samples = cli_override.n_samples
        if cli_override.clash_policy is not None:
            cfg.clash_policy = cli_override.clash_policy
        if cli_override.blind is not None:
            cfg.blind = cli_override.blind
        if cli_override.docking_batch_limit is not None:
            cfg.docking_batch_limit = cli_override.docking_batch_limit
        if cli_override.scoring_batch_size is not None:
            cfg.scoring_batch_size = cli_override.scoring_batch_size
        if cli_override.rmsd_dedup is not None:
            cfg.rmsd_dedup = cli_override.rmsd_dedup
        if cli_override.hybrid_rmsd_dedup is not None:
            cfg.hybrid_rmsd_dedup = cli_override.hybrid_rmsd_dedup
        if cli_override.hybrid_matcha_fraction is not None:
            cfg.hybrid_matcha_fraction = cli_override.hybrid_matcha_fraction
        if cli_override.keep_workdir:
            cfg.keep_workdir = True

    cfg.engine = cfg.normalized_engine()
    cfg.clash_policy = cfg.normalized_clash_policy() if cfg.clash_policy is not None else "relaxed"
    cfg.n_samples = 20 if cfg.n_samples is None else max(1, int(cfg.n_samples))
    cfg.blind = False if cfg.blind is None else bool(cfg.blind)
    cfg.docking_batch_limit = 15000 if cfg.docking_batch_limit is None else int(cfg.docking_batch_limit)
    cfg.scoring_batch_size = 4 if cfg.scoring_batch_size is None else int(cfg.scoring_batch_size)
    cfg.rmsd_dedup = 0.6 if cfg.rmsd_dedup is None else float(cfg.rmsd_dedup)
    cfg.hybrid_rmsd_dedup = 0.75 if cfg.hybrid_rmsd_dedup is None else float(cfg.hybrid_rmsd_dedup)
    cfg.hybrid_matcha_fraction = 0.5 if cfg.hybrid_matcha_fraction is None else float(cfg.hybrid_matcha_fraction)
    return cfg


def resolve_matcha_runtime(cfg: MatchaConfig) -> MatchaRuntime:
    """Locate Matcha's isolated Python venv, checkpoints, source package, and caches."""
    candidates: list[Path] = []
    for raw in (
        cfg.matcha_dir,
        os.environ.get("CUDA_IFD_MATCHA_DIR"),
        *DEFAULT_MATCHA_SEARCH_DIRS,
    ):
        if raw:
            p = Path(raw).expanduser()
            if p not in candidates:
                candidates.append(p)

    python_bin: Path | None = None
    explicit_py = cfg.matcha_python or os.environ.get("CUDA_IFD_MATCHA_PYTHON")
    if explicit_py:
        p = Path(explicit_py).expanduser()
        if p.exists():
            python_bin = p
    if python_bin is None:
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
            f"Could not find Matcha Python environment (searched: {searched}). "
            "Pass --matcha-dir <path> or set CUDA_IFD_MATCHA_DIR."
        )

    checkpoints_dir: Path | None = None
    explicit_ckpt = cfg.checkpoints_dir or os.environ.get("CUDA_IFD_MATCHA_CHECKPOINTS")
    ckpt_candidates: list[Path] = []
    if explicit_ckpt:
        ckpt_candidates.append(Path(explicit_ckpt).expanduser())
    for base in candidates:
        ckpt_candidates.append(base / "checkpoints")
    for c in ckpt_candidates:
        if (c / "pipeline" / "stage1").exists():
            checkpoints_dir = c
            break

    if checkpoints_dir is None:
        searched = ", ".join(str(c) for c in ckpt_candidates)
        raise FileNotFoundError(
            f"Could not find Matcha checkpoints (pipeline/stage1) in: {searched}. "
            "Pass --matcha-checkpoints <path> or set CUDA_IFD_MATCHA_CHECKPOINTS."
        )

    matcha_repo: Path | None = None
    for base in candidates:
        for sub in (base / "src", base):
            if (sub / "matcha" / "cli.py").exists():
                matcha_repo = sub
                break
        if matcha_repo is not None:
            break

    hf_home: Path | None = None
    hf_candidates: list[Path] = []
    for raw in (cfg.hf_home, os.environ.get("CUDA_IFD_MATCHA_HF_HOME"), os.environ.get("HF_HOME")):
        if raw:
            hf_candidates.append(Path(raw).expanduser())
    for base in candidates:
        hf_candidates.append(base / "hf")
    for h in hf_candidates:
        if (h / "hub" / "models--facebook--esm2_t12_35M_UR50D").exists():
            hf_home = h
            break
    if hf_home is None:
        for h in hf_candidates:
            if h.exists():
                hf_home = h
                break

    cache_raw = cfg.cache_dir or os.environ.get("CUDA_IFD_MATCHA_CACHE")
    cache_dir = Path(cache_raw).expanduser() if cache_raw else (Path.home() / ".cache" / "cuda-ifd" / "matcha_esm")

    return MatchaRuntime(
        python_bin=python_bin,
        checkpoints_dir=checkpoints_dir,
        matcha_repo=matcha_repo,
        hf_home=hf_home,
        cache_dir=cache_dir,
    )


def _heavy_graph_from_maestro(lig_st) -> tuple[list[int], list[int], list[set[int]]]:
    """Return 0-based heavy atom indices in lig_st, atomic numbers, and adjacency sets."""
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
    """Map each target heavy-atom index i -> source heavy-atom index mapping[i]."""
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
    max_steps = 200_000

    def _backtrack(pos: int) -> bool:
        if pos == n:
            return True
        steps[0] += 1
        if steps[0] > max_steps:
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
    """Compute a 3x3 proper rotation matrix R (det=+1) mapping src_vecs -> dst_vecs."""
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
    """Transfer Matcha heavy-atom coords onto lig_st and reconstruct hydrogens in local frames."""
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
    clash_policy: str = "relaxed",
    blind: bool = False,
    max_poses: int = 20,
    rmsd_dedup: float = 0.6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter, rank, and deduplicate Matcha poses for GPU PRIME_REFINEMENT."""
    policy = clash_policy.strip().lower()
    heavy_mask = np.array([a.atomic_number > 1 for a in lig_st.atom], dtype=bool)
    n_raw = len(samples_meta)
    if n_raw == 0:
        return [], {"n_raw": 0, "n_kept": 0, "n_pb4": 0, "n_intramol_ok": 0, "best_error": float("inf")}

    scored: list[tuple[tuple[float, ...], dict[str, Any]]] = []
    n_pb4 = 0
    n_intramol_ok = 0

    for idx, meta in enumerate(samples_meta):
        hc = heavy_coords_stack[idx]
        if not np.all(np.isfinite(hc)):
            continue
        err = float(meta.get("error_estimate_0", float("inf")))
        pb_count = int(meta.get("pb_passed_count", 0))
        not_far = bool(meta.get("not_far", True))
        no_int_clash = bool(meta.get("no_int_clash", True))
        no_clash = bool(meta.get("no_clash", True))
        no_vol_clash = bool(meta.get("no_vol_clash", True))
        buried_frac = float(meta.get("buried_frac", 0.0))
        intramol_ok = bool(meta.get("intramol_valid", True))

        if pb_count == 4:
            n_pb4 += 1
        if intramol_ok and no_int_clash:
            n_intramol_ok += 1

        try:
            full_xyz = transfer_heavy_coords_to_maestro(lig_st, hc, heavy_elements, heavy_bonds)
        except Exception:
            continue

        if policy == "strict":
            tier = 0 if (intramol_ok and pb_count == 4) else (1 if (intramol_ok and no_int_clash) else 2)
            rank_val = err
        elif policy == "relaxed":
            in_pocket_ok = True if blind else not_far
            if intramol_ok and no_int_clash and in_pocket_ok:
                tier = 0
            elif intramol_ok and no_int_clash:
                tier = 1
            else:
                tier = 2
            rank_val = err - (0.15 if no_clash else 0.0) - (0.10 if no_vol_clash else 0.0)
        else:
            tier = 0
            rank_val = err

        proxy_gscore = float(np.clip(-8.0 + 0.2 * err, -20.0, 10.0))
        pose_dict = {
            "coords": full_xyz,
            "score": {
                "gscore": proxy_gscore,
                "evdw": 0.0,
                "ecoul": 0.0,
                "hbond": 0.0,
                "lipo": 0.0,
                "emodel": float(err),
                "matcha_error": err,
                "matcha_pb_count": pb_count,
                "matcha_not_far": not_far,
                "matcha_no_int_clash": no_int_clash,
                "matcha_no_clash": no_clash,
                "matcha_no_vol_clash": no_vol_clash,
                "matcha_buried_frac": buried_frac,
                "matcha_intramol_valid": intramol_ok,
                "pose_source": "matcha",
            },
        }
        scored.append(((float(tier), float(rank_val), float(err), float(idx)), pose_dict))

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

    best_err = min((p["score"]["matcha_error"] for p in kept), default=float("inf"))
    stats = {
        "n_raw": n_raw,
        "n_kept": len(kept),
        "n_pb4": n_pb4,
        "n_intramol_ok": n_intramol_ok,
        "best_error": best_err,
        "used_fallback_tier": (len(preferred) == 0 and len(kept) > 0),
    }
    return kept, stats


def merge_hybrid_pose_pools(
    matcha_poses: list[dict[str, Any]],
    grid_poses: list[dict[str, Any]],
    lig_st,
    *,
    max_poses: int = 20,
    rmsd_dedup: float = 0.75,
    matcha_fraction: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Interleave Matcha and GPU grid pose pools with heavy-atom RMSD deduplication."""
    heavy_mask = np.array([a.atomic_number > 1 for a in lig_st.atom], dtype=bool)
    frac = min(max(float(matcha_fraction), 0.0), 1.0)
    target_matcha = int(round(max_poses * frac))
    target_grid = max_poses - target_matcha

    m_list = []
    for p in matcha_poses:
        sc = dict(p.get("score", {}))
        sc.setdefault("pose_source", "matcha")
        m_list.append({**p, "score": sc})

    g_list = []
    for p in grid_poses:
        sc = dict(p.get("score", {}))
        sc.setdefault("pose_source", "grid")
        g_list.append({**p, "score": sc})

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
    """Map logical device_id through an already-set CUDA_VISIBLE_DEVICES list."""
    existing = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if existing:
        devs = [d.strip() for d in existing.split(",") if d.strip()]
        if 0 <= device_id < len(devs):
            return devs[device_id]
        if devs:
            return devs[0]
    return str(device_id)


def _build_isolated_worker_env(device_id: int, hf_home: Path | None) -> dict[str, str]:
    """Build a clean environment for Matcha's Python venv without Schrodinger runtime leakage."""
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
    """Run Matcha once in an isolated subprocess for a batch of ligands against one receptor.

    Each item in lig_items must have:
      - "uid": str
      - "lig_st": Schrodinger Structure
      - "box_center": np.ndarray | list[float] | None
      - optional "max_poses": int
    """
    if not lig_items:
        return {}, {"esm_cache_hit": False, "n_ligands": 0, "wall_time_s": 0.0}

    runtime = resolve_matcha_runtime(cfg)
    worker_script = Path(__file__).resolve().with_name("matcha_worker.py")
    if not worker_script.exists():
        raise FileNotFoundError(f"Matcha worker script not found: {worker_script}")

    t0 = time.perf_counter()
    tmp_root = Path(tempfile.mkdtemp(prefix="cuda_ifd_matcha_"))
    try:
        rec_pdb = tmp_root / "receptor_intact.pdb"
        _export_receptor_pdb(receptor_st, rec_pdb)

        lig_entries = []
        lig_map: dict[str, dict[str, Any]] = {}
        for item in lig_items:
            uid = str(item["uid"])
            lig_st = item["lig_st"]
            sdf_path = tmp_root / f"{uid}.sdf"
            _export_ligand_heavy_sdf(lig_st, sdf_path)
            center = item.get("box_center")
            center_list = [float(x) for x in center] if (center is not None and not cfg.blind) else None
            lig_entries.append({"uid": uid, "sdf_path": str(sdf_path), "box_center": center_list})
            lig_map[uid] = item

        n_samples = max(int(cfg.n_samples or 20), int(max_poses_per_lig))
        out_json = tmp_root / "matcha_output.json"
        out_npz = tmp_root / "matcha_coords.npz"
        spec_json = tmp_root / "matcha_spec.json"
        spec_payload = {
            "receptor_pdb": str(rec_pdb),
            "checkpoints_dir": str(runtime.checkpoints_dir),
            "matcha_repo": str(runtime.matcha_repo) if runtime.matcha_repo else None,
            "hf_home": str(runtime.hf_home) if runtime.hf_home else None,
            "cache_dir": str(runtime.cache_dir),
            "work_dir": str(tmp_root / "work"),
            "out_json": str(out_json),
            "out_npz": str(out_npz),
            "run_name": "cuda_ifd_matcha",
            "n_samples": n_samples,
            "docking_batch_limit": int(cfg.docking_batch_limit or 15000),
            "scoring_batch_size": int(cfg.scoring_batch_size or 4),
            "blind": bool(cfg.blind),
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
                f"Matcha worker failed (rc={proc.returncode}) using {runtime.python_bin}:\n{tail}"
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
                results[uid] = ([], {"n_raw": 0, "n_kept": 0, "n_pb4": 0, "best_error": float("inf")})
                continue
            poses, stats = filter_and_rank_matcha_poses(
                item["lig_st"],
                samples_meta,
                npz[uid],
                ldata["heavy_elements"],
                ldata["heavy_bonds"],
                clash_policy=cfg.clash_policy or "relaxed",
                blind=bool(payload.get("blind", cfg.blind)),
                max_poses=int(item.get("max_poses", max_poses_per_lig)),
                rmsd_dedup=float(cfg.rmsd_dedup if cfg.rmsd_dedup is not None else 0.6),
            )
            results[uid] = (poses, stats)

        batch_meta = {
            "esm_cache_hit": bool(payload.get("esm_cache_hit", False)),
            "esm_time_s": float(payload.get("esm_time_s", 0.0)),
            "inference_time_s": float(payload.get("inference_time_s", 0.0)),
            "filter_time_s": float(payload.get("filter_time_s", 0.0)),
            "worker_total_s": float(payload.get("total_time_s", 0.0)),
            "wall_time_s": time.perf_counter() - t0,
            "blind": bool(payload.get("blind", cfg.blind)),
            "n_samples": n_samples,
            "n_ligands": len(lig_items),
            "workdir": str(tmp_root) if cfg.keep_workdir else None,
        }
        return results, batch_meta
    finally:
        if not cfg.keep_workdir:
            shutil.rmtree(tmp_root, ignore_errors=True)

