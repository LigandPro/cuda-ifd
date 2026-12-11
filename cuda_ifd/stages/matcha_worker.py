"""Isolated Matcha 2.0.0 + GNINA batch worker executed inside Matcha's PyTorch/CUDA venv."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _configure_env(spec: dict[str, Any]) -> None:
    matcha_repo = spec.get("matcha_repo")
    if matcha_repo and str(matcha_repo) not in sys.path:
        sys.path.insert(0, str(matcha_repo))

    hf_home = spec.get("hf_home")
    if hf_home:
        os.environ["HF_HOME"] = str(hf_home)
        esm_snap = Path(hf_home) / "hub" / "models--facebook--esm2_t12_35M_UR50D"
        if esm_snap.exists():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    os.environ.setdefault("PYTHONWARNINGS", "ignore")


def _compute_or_load_receptors_esm(
    uid_to_receptor: dict[str, Path],
    conf: Any,
    cache_dir: Path,
) -> tuple[bool, float]:
    import torch
    from deli import save_json
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from matcha.utils.esm_utils import get_structure_from_file, get_tokens, get_embeddings_residue
    from matcha.utils.paths import get_sequences_path, get_esm_embeddings_path

    t0 = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    unique_receptors = sorted(set(uid_to_receptor.values()), key=str)
    rec_seqs: dict[Path, list[str]] = {}
    rec_embs: dict[Path, list[Any]] = {}
    misses: list[tuple[Path, str, Path]] = []
    all_hits = True

    for rec_pdb in unique_receptors:
        chain_sequences = get_structure_from_file(str(rec_pdb))
        if not chain_sequences:
            raise RuntimeError(f"Matcha could not extract any protein CA chains from {rec_pdb}")
        rec_seqs[rec_pdb] = chain_sequences
        seq_hash = hashlib.sha256("\n".join(chain_sequences).encode("utf-8")).hexdigest()[:20]
        cache_file = cache_dir / f"esm2_t12_35M_{seq_hash}.pt"
        loaded = None
        if cache_file.exists():
            try:
                payload = torch.load(str(cache_file), map_location="cpu", weights_only=False)
                if (
                    isinstance(payload, dict)
                    and payload.get("sequences") == chain_sequences
                    and isinstance(payload.get("embeddings"), list)
                    and len(payload["embeddings"]) == len(chain_sequences)
                ):
                    loaded = payload["embeddings"]
            except Exception:
                loaded = None
        if loaded is not None:
            rec_embs[rec_pdb] = loaded
        else:
            all_hits = False
            misses.append((rec_pdb, seq_hash, cache_file))

    if misses:
        model_checkpoint = "facebook/esm2_t12_35M_UR50D"
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
        model = AutoModelForMaskedLM.from_pretrained(model_checkpoint)
        model.eval()
        model.to(device=device)
        for rec_pdb, seq_hash, cache_file in misses:
            chain_sequences = rec_seqs[rec_pdb]
            tokens = get_tokens(chain_sequences, tokenizer)
            chain_embs = get_embeddings_residue(tokens=tokens, esm_model=model, device=device)
            rec_embs[rec_pdb] = chain_embs
            tmp_cache = cache_dir / f".esm2_t12_35M_{seq_hash}.{os.getpid()}.tmp.pt"
            try:
                torch.save({"sequences": chain_sequences, "embeddings": chain_embs}, str(tmp_cache))
                os.replace(str(tmp_cache), str(cache_file))
            except Exception:
                if tmp_cache.exists():
                    tmp_cache.unlink(missing_ok=True)
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    os.makedirs(conf.data_folder, exist_ok=True)
    id2seq: dict[str, str] = {}
    emb_dict: dict[str, Any] = {}
    for uid, rec_pdb in uid_to_receptor.items():
        for ch_idx, (seq, emb) in enumerate(zip(rec_seqs[rec_pdb], rec_embs[rec_pdb])):
            k = f"{uid}_chain_{ch_idx}"
            id2seq[k] = seq
            emb_dict[k] = emb

    save_json(id2seq, get_sequences_path("any_conf", conf))
    torch.save(emb_dict, get_esm_embeddings_path("any_conf", conf))
    return all_hits, time.perf_counter() - t0


def _extract_heavy_from_mol(mol: Any) -> tuple[np.ndarray, list[int], list[list[Any]]]:
    conf = mol.GetConformer()
    heavy_old_to_new: dict[int, int] = {}
    heavy_elements: list[int] = []
    coords_list: list[list[float]] = []
    for atom in mol.GetAtoms():
        z = int(atom.GetAtomicNum())
        if z > 1:
            idx = atom.GetIdx()
            heavy_old_to_new[idx] = len(heavy_elements)
            heavy_elements.append(z)
            p = conf.GetAtomPosition(idx)
            coords_list.append([float(p.x), float(p.y), float(p.z)])

    heavy_bonds: list[list[Any]] = []
    for bond in mol.GetBonds():
        a = heavy_old_to_new.get(bond.GetBeginAtomIdx())
        b = heavy_old_to_new.get(bond.GetEndAtomIdx())
        if a is not None and b is not None and a != b:
            heavy_bonds.append([a, b, float(bond.GetBondTypeAsDouble())])

    return np.asarray(coords_list, dtype=np.float64), heavy_elements, heavy_bonds


def _check_intramol_geometry(coords: np.ndarray, heavy_bonds: list[list[Any]]) -> bool:
    n = coords.shape[0]
    if n == 0 or not np.all(np.isfinite(coords)):
        return False
    bonded: set[tuple[int, int]] = set()
    for bond in heavy_bonds:
        i, j = int(bond[0]), int(bond[1])
        a, b = (i, j) if i < j else (j, i)
        bonded.add((a, b))
        d = float(np.linalg.norm(coords[i] - coords[j]))
        if d < 0.70 or d > 2.85:
            return False
    if n > 1:
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) not in bonded and dist[i, j] < 0.75:
                    return False
    return True


def run_worker(spec_path: Path) -> None:
    t_total = time.perf_counter()
    spec = json.loads(spec_path.read_text())
    _configure_env(spec)

    import torch
    from omegaconf import OmegaConf
    from rdkit import Chem
    from matcha.cli import DEFAULT_CONF
    from matcha.scoring import create_scorer, get_composite_score
    from matcha.utils.inference_utils import compute_fast_filters_from_sdf, run_v2_inference_pipeline

    default_receptor_pdb = Path(spec["receptor_pdb"]).resolve() if spec.get("receptor_pdb") else None
    checkpoints_dir = Path(spec["checkpoints_dir"]).resolve()
    gnina_bin = str(spec["gnina_bin"]) if spec.get("gnina_bin") else None
    work_dir = Path(spec["work_dir"]).resolve()
    cache_dir = Path(spec["cache_dir"]).resolve()
    out_json = Path(spec["out_json"]).resolve()
    out_npz = Path(spec["out_npz"]).resolve()

    n_samples = int(spec.get("n_samples", 20))
    blind = bool(spec.get("blind", False))
    scorer_mode = str(spec.get("scorer", "gnina_fast")).strip().lower()
    gnina_workers = max(1, int(spec.get("gnina_workers", 8)))
    run_filters = bool(spec.get("run_filters", False))
    ligands = list(spec["ligands"])
    run_name = str(spec.get("run_name", "cuda_ifd_matcha"))

    dataset_dir = work_dir / "datasets" / "any_conf"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    molecule_uids: list[str] = []
    uid_to_receptor: dict[str, Path] = {}
    pocket_centers: dict[str, list[dict[str, Any]]] = {}
    any_center = False

    for item in ligands:
        uid = str(item["uid"])
        item_rec = Path(item["receptor_pdb"]).resolve() if item.get("receptor_pdb") else default_receptor_pdb
        if item_rec is None:
            raise ValueError(f"Missing receptor_pdb for ligand {uid}")
        sdf_src = Path(item["sdf_path"]).resolve()
        sample_dir = dataset_dir / uid
        sample_dir.mkdir(parents=True, exist_ok=True)

        prot_dst = sample_dir / f"{uid}_protein.pdb"
        if not prot_dst.exists():
            try:
                os.symlink(item_rec, prot_dst)
            except OSError:
                shutil.copyfile(item_rec, prot_dst)

        shutil.copyfile(sdf_src, sample_dir / f"{uid}_ligand.sdf")
        molecule_uids.append(uid)
        uid_to_receptor[uid] = item_rec

        center = item.get("box_center")
        if (not blind) and center is not None:
            any_center = True
            c_arr = np.asarray(center, dtype=np.float64)
            p_arr = np.zeros(3, dtype=np.float64)
            for conf_idx in range(n_samples):
                pocket_centers[f"{uid}_mol0_conf{conf_idx}"] = [
                    {"tr_pred_init": c_arr, "full_protein_center": p_arr}
                ]

    pocket_centers_filename: Path | None = None
    if any_center and not blind:
        pocket_centers_filename = work_dir / "stage1_any_conf.npy"
        np.save(pocket_centers_filename, [pocket_centers])

    base_conf = OmegaConf.create(DEFAULT_CONF)
    conf = OmegaConf.merge(
        base_conf,
        {
            "test_dataset_types": ["any_conf"],
            "cache_path": str(work_dir / "cache"),
            "data_folder": str(work_dir / "data"),
            "inference_results_folder": str(work_dir / "runs"),
            "checkpoints_folder": str(checkpoints_dir),
            "results_folder": str(checkpoints_dir),
            "any_data_dir": str(dataset_dir),
        },
    )

    esm_cache_hit, esm_time_s = _compute_or_load_receptors_esm(
        uid_to_receptor, conf, cache_dir
    )

    t_inf = time.perf_counter()
    run_v2_inference_pipeline(
        copy.deepcopy(conf),
        run_name,
        n_samples,
        pocket_centers_filename=pocket_centers_filename,
        docking_batch_limit=15000,
        num_workers=4,
    )
    inf_time_s = time.perf_counter() - t_inf

    preds_root = Path(conf.inference_results_folder) / run_name / "any_conf"
    sdf_raw_dir = preds_root / "sdf_predictions"
    sdf_min_dir = preds_root / "minimized_sdf_predictions"

    gnina_time_s = 0.0
    if scorer_mode != "none" and gnina_bin:
        t_gnina = time.perf_counter()
        minimize_flag = scorer_mode == "gnina"
        scorer = create_scorer("gnina", scorer_path=gnina_bin, minimize=minimize_flag)
        sdf_min_dir.mkdir(parents=True, exist_ok=True)
        rec_groups: dict[Path, list[str]] = {}
        for uid, rec_p in uid_to_receptor.items():
            rec_groups.setdefault(rec_p, []).append(uid)
        if len(rec_groups) == 1:
            only_rec = next(iter(rec_groups))
            scorer.score_poses(
                str(only_rec),
                str(sdf_raw_dir),
                str(sdf_min_dir),
                device=0,
                workers=min(gnina_workers, max(1, len(molecule_uids))),
            )
        else:
            for g_idx, (rec_p, g_uids) in enumerate(rec_groups.items()):
                sub_in = work_dir / f"gnina_in_{g_idx:04d}"
                sub_in.mkdir(parents=True, exist_ok=True)
                for uid in g_uids:
                    src_sdf = sdf_raw_dir / f"{uid}.sdf"
                    if src_sdf.exists():
                        dst_sdf = sub_in / f"{uid}.sdf"
                        if not dst_sdf.exists():
                            try:
                                os.symlink(src_sdf, dst_sdf)
                            except OSError:
                                shutil.copyfile(src_sdf, dst_sdf)
                scorer.score_poses(
                    str(rec_p),
                    str(sub_in),
                    str(sdf_min_dir),
                    device=0,
                    workers=min(gnina_workers, max(1, len(g_uids))),
                )
        gnina_time_s = time.perf_counter() - t_gnina

    flt_time_s = 0.0
    if run_filters:
        t_flt = time.perf_counter()
        sdf_kind = "minimized" if (scorer_mode != "none" and sdf_min_dir.exists()) else "raw"
        compute_fast_filters_from_sdf(conf, run_name, sdf_type=sdf_kind, n_preds_to_use=n_samples)
        flt_time_s = time.perf_counter() - t_flt

    filters_path = preds_root / ("filters_results_minimized.json" if scorer_mode != "none" else "filters_results_raw.json")
    pb_filters: dict[str, Any] = json.loads(filters_path.read_text()) if filters_path.exists() else {}

    npz_arrays: dict[str, np.ndarray] = {}
    results_by_uid: dict[str, Any] = {}

    for uid in molecule_uids:
        sdf_path = sdf_min_dir / f"{uid}.sdf"
        if not sdf_path.exists():
            sdf_path = sdf_raw_dir / f"{uid}.sdf"
        if not sdf_path.exists():
            results_by_uid[uid] = {"error": f"Missing SDF output for {uid}", "samples": []}
            continue

        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        fdata = pb_filters.get(uid, {})

        heavy_elements: list[int] = []
        heavy_bonds: list[list[Any]] = []
        samples_out = []
        coord_stack = []

        for s_idx, mol in enumerate(mols):
            pos, elems, bonds = _extract_heavy_from_mol(mol)
            if not heavy_elements:
                heavy_elements = elems
                heavy_bonds = bonds
            if len(elems) != len(heavy_elements):
                continue

            if scorer_mode == "none":
                gnina_score = float(s_idx)
                cnn_score = max(0.01, 1.0 - 0.02 * s_idx)
                min_aff = -8.0 + 0.05 * s_idx
            else:
                try:
                    gnina_score = float(get_composite_score(mol))
                except Exception:
                    gnina_score = float(s_idx)
                cnn_score = float(mol.GetProp("CNNscore")) if mol.HasProp("CNNscore") else 0.0
                min_aff = float(mol.GetProp("minimizedAffinity")) if mol.HasProp("minimizedAffinity") else 0.0

            def _fget(key: str, default: Any) -> Any:
                arr = fdata.get(key, [])
                return arr[s_idx] if s_idx < len(arr) else default

            pb_count = int(_fget("posebusters_filters_passed_count_fast", 0))
            not_far = bool(_fget("not_too_far_away", True))
            no_int_clash = bool(_fget("no_internal_clash", True))
            no_clash = bool(_fget("no_clashes", True))
            no_vol_clash = bool(_fget("no_volume_clash", True))
            buried_frac = float(_fget("is_buried_fraction", 0.0))
            intramol_ok = _check_intramol_geometry(pos, bonds)

            coord_stack.append(pos)
            samples_out.append(
                {
                    "sample_idx": s_idx,
                    "ranking_score": gnina_score,
                    "cnn_score": cnn_score,
                    "minimized_affinity": min_aff,
                    "pb_passed_count": pb_count,
                    "not_far": not_far,
                    "no_int_clash": no_int_clash,
                    "no_clash": no_clash,
                    "no_vol_clash": no_vol_clash,
                    "buried_frac": buried_frac,
                    "intramol_valid": intramol_ok,
                }
            )

        if coord_stack:
            npz_arrays[uid] = np.stack(coord_stack, axis=0)
        results_by_uid[uid] = {
            "heavy_elements": heavy_elements,
            "heavy_bonds": heavy_bonds,
            "samples": samples_out,
        }

    np.savez(str(out_npz), **npz_arrays)
    out_payload = {
        "esm_cache_hit": esm_cache_hit,
        "esm_time_s": esm_time_s,
        "inference_time_s": inf_time_s,
        "gnina_time_s": gnina_time_s,
        "filter_time_s": flt_time_s,
        "total_time_s": time.perf_counter() - t_total,
        "blind": blind or (not any_center),
        "n_samples": n_samples,
        "ligands": results_by_uid,
    }
    tmp_json = out_json.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps(out_payload))
    os.replace(str(tmp_json), str(out_json))

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Isolated Matcha 2.0.0 + GNINA batch worker for CUDA-IFD")
    ap.add_argument("--spec", required=True, type=Path)
    args = ap.parse_args()
    run_worker(args.spec)


if __name__ == "__main__":
    main()
