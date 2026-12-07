"""Isolated Matcha batch worker executed inside Matcha's PyTorch/CUDA venv.

Reads a JSON job specification, reuses or builds a persistent disk cache of
ESM-2 embeddings for the single target receptor, runs Matcha's 3-stage
Riemannian flow matching + scoring + fast PoseBusters filters once across the
entire ligand batch, and emits compact JSON metadata plus an NPZ coordinate
archive before exiting so PyTorch releases all GPU memory cleanly.
"""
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


def _compute_or_load_receptor_esm(
    receptor_pdb: Path,
    molecule_uids: list[str],
    conf: Any,
    cache_dir: Path,
) -> tuple[bool, float]:
    """Compute or reuse cached ESM-2 embeddings for one receptor across all ligands."""
    import torch
    from deli import save_json
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    from matcha.utils.esm_utils import get_structure_from_file, get_tokens, get_embeddings_residue
    from matcha.utils.paths import get_sequences_path, get_esm_embeddings_path

    t0 = time.perf_counter()
    chain_sequences = get_structure_from_file(str(receptor_pdb))
    if not chain_sequences:
        raise RuntimeError(f"Matcha could not extract any protein CA chains from {receptor_pdb}")

    seq_key = "\n".join(chain_sequences)
    seq_hash = hashlib.sha256(seq_key.encode("utf-8")).hexdigest()[:20]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"esm2_t12_35M_{seq_hash}.pt"

    chain_embs: list[Any] | None = None
    cache_hit = False
    if cache_file.exists():
        try:
            payload = torch.load(str(cache_file), map_location="cpu", weights_only=False)
            if (
                isinstance(payload, dict)
                and payload.get("sequences") == chain_sequences
                and isinstance(payload.get("embeddings"), list)
                and len(payload["embeddings"]) == len(chain_sequences)
            ):
                chain_embs = payload["embeddings"]
                cache_hit = True
        except Exception:
            chain_embs = None

    if chain_embs is None:
        model_checkpoint = "facebook/esm2_t12_35M_UR50D"
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
        model = AutoModelForMaskedLM.from_pretrained(model_checkpoint)
        model.eval()
        model.to(device=device)
        tokens = get_tokens(chain_sequences, tokenizer)
        chain_embs = get_embeddings_residue(tokens=tokens, esm_model=model, device=device)
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        tmp_cache = cache_dir / f".esm2_t12_35M_{seq_hash}.{os.getpid()}.tmp.pt"
        try:
            torch.save({"sequences": chain_sequences, "embeddings": chain_embs}, str(tmp_cache))
            os.replace(str(tmp_cache), str(cache_file))
        except Exception:
            if tmp_cache.exists():
                tmp_cache.unlink(missing_ok=True)

    os.makedirs(conf.data_folder, exist_ok=True)
    id2seq: dict[str, str] = {}
    emb_dict: dict[str, Any] = {}
    for uid in molecule_uids:
        for ch_idx, (seq, emb) in enumerate(zip(chain_sequences, chain_embs)):
            k = f"{uid}_chain_{ch_idx}"
            id2seq[k] = seq
            emb_dict[k] = emb

    seq_path = get_sequences_path("any_conf", conf)
    emb_path = get_esm_embeddings_path("any_conf", conf)
    save_json(id2seq, seq_path)
    torch.save(emb_dict, emb_path)
    return cache_hit, time.perf_counter() - t0


def _check_intramol_geometry(orig_mol: Any, coords: np.ndarray) -> tuple[bool, float, float]:
    """Verify bonded heavy-atom lengths and absence of collapsed non-bonded heavy pairs."""
    n = int(orig_mol.GetNumAtoms())
    if coords.shape != (n, 3) or not np.all(np.isfinite(coords)):
        return False, 0.0, 0.0

    bonded: set[tuple[int, int]] = set()
    max_bond_err = 0.0
    for bond in orig_mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        a, b = (i, j) if i < j else (j, i)
        bonded.add((a, b))
        d = float(np.linalg.norm(coords[i] - coords[j]))
        if d < 0.70 or d > 2.85:
            return False, d, 0.0
        max_bond_err = max(max_bond_err, d)

    min_nonbond = 99.0
    if n > 1:
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in bonded:
                    continue
                if dist[i, j] < min_nonbond:
                    min_nonbond = float(dist[i, j])
        if min_nonbond < 0.75:
            return False, max_bond_err, min_nonbond

    return True, max_bond_err, min_nonbond


def run_worker(spec_path: Path) -> None:
    t_total = time.perf_counter()
    spec = json.loads(spec_path.read_text())
    _configure_env(spec)

    import torch
    from omegaconf import OmegaConf
    from rdkit import Chem
    from matcha.cli import DEFAULT_CONF
    from matcha.utils.inference_utils import run_inference_pipeline, compute_fast_filters

    receptor_pdb = Path(spec["receptor_pdb"]).resolve()
    checkpoints_dir = Path(spec["checkpoints_dir"]).resolve()
    work_dir = Path(spec["work_dir"]).resolve()
    cache_dir = Path(spec["cache_dir"]).resolve()
    out_json = Path(spec["out_json"]).resolve()
    out_npz = Path(spec["out_npz"]).resolve()

    n_samples = int(spec.get("n_samples", 20))
    docking_batch_limit = int(spec.get("docking_batch_limit", 15000))
    scoring_batch_size = int(spec.get("scoring_batch_size", 4))
    num_workers = int(spec.get("num_workers", 4))
    blind = bool(spec.get("blind", False))
    ligands = list(spec["ligands"])
    run_name = str(spec.get("run_name", "cuda_ifd_matcha"))

    dataset_dir = work_dir / "datasets" / "any_conf"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    molecule_uids: list[str] = []
    pocket_centers: dict[str, list[dict[str, Any]]] = {}
    any_center = False

    for item in ligands:
        uid = str(item["uid"])
        sdf_src = Path(item["sdf_path"]).resolve()
        sample_dir = dataset_dir / uid
        sample_dir.mkdir(parents=True, exist_ok=True)

        prot_dst = sample_dir / f"{uid}_protein.pdb"
        if not prot_dst.exists():
            try:
                os.symlink(receptor_pdb, prot_dst)
            except OSError:
                shutil.copyfile(receptor_pdb, prot_dst)

        lig_dst = sample_dir / f"{uid}_ligand.sdf"
        shutil.copyfile(sdf_src, lig_dst)
        molecule_uids.append(uid)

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
            "any_data_dir": str(dataset_dir),
        },
    )

    esm_cache_hit, esm_time_s = _compute_or_load_receptor_esm(
        receptor_pdb, molecule_uids, conf, cache_dir
    )

    t_inf = time.perf_counter()
    run_inference_pipeline(
        copy.deepcopy(conf),
        run_name,
        n_samples,
        pocket_centers_filename,
        docking_batch_limit=docking_batch_limit,
        scoring_batch_size=scoring_batch_size,
        num_workers=num_workers,
    )
    inf_time_s = time.perf_counter() - t_inf

    t_flt = time.perf_counter()
    compute_fast_filters(conf, run_name, n_samples)
    flt_time_s = time.perf_counter() - t_flt

    fast_metrics_path = Path(conf.inference_results_folder) / run_name / "any_conf_final_preds_fast_metrics.npy"
    metrics = np.load(fast_metrics_path, allow_pickle=True).item()

    npz_arrays: dict[str, np.ndarray] = {}
    results_by_uid: dict[str, Any] = {}

    for uid in molecule_uids:
        mkey = f"{uid}_mol0" if f"{uid}_mol0" in metrics else uid
        if mkey not in metrics:
            results_by_uid[uid] = {"error": f"No Matcha predictions returned for {uid}", "samples": []}
            continue

        mdata = metrics[mkey]
        orig_mol = mdata["orig_mol"]
        heavy_elements = [int(a.GetAtomicNum()) for a in orig_mol.GetAtoms()]
        heavy_bonds = [
            [int(b.GetBeginAtomIdx()), int(b.GetEndAtomIdx()), float(b.GetBondTypeAsDouble())]
            for b in orig_mol.GetBonds()
        ]

        samples_out = []
        coord_stack = []
        for s_idx, sm in enumerate(mdata["sample_metrics"]):
            pos = np.asarray(sm["pred_pos"], dtype=np.float64)
            err = float(sm.get("error_estimate_0", float("inf")))
            pb_count = int(sm.get("posebusters_filters_passed_count_fast", 0))
            pb_raw = sm.get("posebusters_filters_fast", [])
            not_far = bool(pb_raw[0]) if len(pb_raw) > 0 else True
            no_int_clash = bool(pb_raw[1]) if len(pb_raw) > 1 else True
            no_clash = bool(pb_raw[2]) if len(pb_raw) > 2 else True
            no_vol_clash = bool(pb_raw[3]) if len(pb_raw) > 3 else True
            buried_frac = float(pb_raw[4]) if len(pb_raw) > 4 else 0.0
            intramol_ok, max_bond, min_nb = _check_intramol_geometry(orig_mol, pos)

            coord_stack.append(pos)
            samples_out.append(
                {
                    "sample_idx": s_idx,
                    "error_estimate_0": err,
                    "pb_passed_count": pb_count,
                    "not_far": not_far,
                    "no_int_clash": no_int_clash,
                    "no_clash": no_clash,
                    "no_vol_clash": no_vol_clash,
                    "buried_frac": buried_frac,
                    "intramol_valid": intramol_ok,
                    "max_bond_len": max_bond,
                    "min_nonbond_dist": min_nb,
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
    ap = argparse.ArgumentParser(description="Isolated Matcha batch worker for CUDA-IFD")
    ap.add_argument("--spec", required=True, type=Path)
    args = ap.parse_args()
    run_worker(args.spec)


if __name__ == "__main__":
    main()

