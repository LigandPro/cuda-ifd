"""STAGE COMPILE_RESIDUE_LIST & PRIME_REFINEMENT (SIDE_PRED + SITE_OPT) on CUDA using Schrodinger MolProbity rotamers."""
import csv
import ctypes
import json
import math
import os
from collections import deque
from pathlib import Path
import numpy as np

from cuda_ifd.cuda_bridge import RotamerResidueSpec, load_lib
from cuda_ifd.ff_extract import extract_opls_from_structure
from cuda_ifd.stages.flex_trim import BB_ATOMS, residue_label

AA3_TO_1 = {
    "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "HIS": "H", "HID": "H", "HIE": "H", "HIP": "H", "ILE": "I", "LEU": "L",
    "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}
CANON_AA3 = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "CYX": "CYS", "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}


def _rotamer_dir() -> Path:
    from cuda_ifd.ff_extract import find_schrodinger_root
    root = find_schrodinger_root()
    matches = sorted(Path(root).glob("psp-v*/data/molprobity_rotamers"))
    if not matches:
        raise FileNotFoundError(f"molprobity_rotamers not found under {root}")
    return matches[-1]


def load_molprobity_rotamers(max_rotamers_per_aa: int = 24):
    """Load Schrodinger's official MolProbity rotamer library (dihedral definitions + chi means + frequencies)."""
    rdir = _rotamer_dir()
    dihed_defs = json.loads((rdir / "dihedral_atom_definitions.json").read_text())
    rot_table = {}
    for aa3 in set(AA3_TO_1.keys()):
        csv_aa = CANON_AA3.get(aa3, aa3)
        csv_path = rdir / f"{csv_aa}.csv"
        if not csv_path.exists():
            continue
        aa1 = AA3_TO_1[aa3]
        if aa1 not in dihed_defs:
            continue
        chi_defs = dihed_defs[aa1]
        n_chi = len(chi_defs)
        rows = []
        with csv_path.open() as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                try:
                    freq = float(row["frequency%"])
                    chis = [float(row[f"chi{k}_mean"]) for k in range(1, n_chi + 1)]
                    rows.append((freq, chis))
                except (KeyError, ValueError):
                    continue
        rows.sort(reverse=True)
        rot_table[aa3] = (chi_defs, rows[:max_rotamers_per_aa])
    return rot_table


def _rodrigues_branch(coords: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, indices: list[int], angle_rad: float):
    u = p_b - p_a
    un = float(np.linalg.norm(u))
    if un < 1e-8 or abs(angle_rad) < 1e-7:
        return
    u = u / un
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    for idx in indices:
        v = coords[idx] - p_a
        coords[idx] = p_a + v * ca + np.cross(u, v) * sa + u * np.dot(u, v) * (1.0 - ca)


def _calc_dihedral(p0, p1, p2, p3) -> float:
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_u = b1 / max(float(np.linalg.norm(b1)), 1e-12)
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    return math.atan2(float(np.dot(np.cross(b1_u, v), w)), float(np.dot(v, w)))


def generate_residue_rotamer_coords(complex_st, res, chi_defs: dict, rot_rows: list):
    """Generate sidechain atom coordinates for native (rot 0) + MolProbity rotamers for one residue."""
    name_to_idx = {a.pdbname.strip(): a.index - 1 for a in res.atom}
    sc_atoms = [a.index - 1 for a in res.atom if a.pdbname.strip() not in BB_ATOMS]
    if not sc_atoms:
        return [], np.zeros((0, 0, 3)), np.zeros(0)

    # Build local residue adjacency to know downstream atoms of each chi bond
    res_set = {a.index - 1 for a in res.atom}
    adj = {i: [] for i in res_set}
    for a in res.atom:
        u = a.index - 1
        for nbr in a.bonded_atoms:
            v = nbr.index - 1
            if v in res_set:
                adj[u].append(v)

    chi_steps = []
    for k in range(1, len(chi_defs) + 1):
        names = [x.strip() for x in chi_defs[f"CHI_{k}"]]
        if not all(nm in name_to_idx for nm in names):
            break
        i0, i1, i2, i3 = [name_to_idx[nm] for nm in names]
        # BFS from i2 not crossing i1 -> downstream atoms rotated by CHI_k
        vis = {i2}
        q = deque([i2])
        while q:
            c = q.popleft()
            for nb in adj[c]:
                if (c == i2 and nb == i1) or nb in vis:
                    continue
                vis.add(nb)
                q.append(nb)
        branch = sorted(vis - {i2})
        chi_steps.append((i0, i1, i2, i3, branch))

    if not chi_steps:
        return [], np.zeros((0, 0, 3)), np.zeros(0)

    base_xyz = np.array(complex_st.getXYZ(), dtype=np.float64)
    all_rot_xyz = [base_xyz[sc_atoms].copy()]  # Rotamer 0 = native crystal rotamer
    all_priors = [0.0]

    for freq, target_chis_deg in rot_rows:
        xyz = base_xyz.copy()
        for step_idx, (i0, i1, i2, i3, branch) in enumerate(chi_steps):
            if step_idx >= len(target_chis_deg):
                break
            cur_chi = _calc_dihedral(xyz[i0], xyz[i1], xyz[i2], xyz[i3])
            tgt_chi = math.radians(target_chis_deg[step_idx])
            delta = tgt_chi - cur_chi
            _rodrigues_branch(xyz, xyz[i1], xyz[i2], branch, delta)
        all_rot_xyz.append(xyz[sc_atoms].copy())
        # Mild statistical prior -RT ln(p) (RT ~ 0.6 kcal/mol)
        all_priors.append(-0.6 * math.log(max(freq / 100.0, 1e-4)))

    return sc_atoms, np.stack(all_rot_xyz, axis=0), np.array(all_priors, dtype=np.float64)


def compile_residue_list(
    complex_st,
    lig_atom_indices: np.ndarray,
    poses_coords: np.ndarray,
    distance_cutoff: float = 5.0,
    mutated_residues: list[str] | None = None,
    residues_to_add: str = "",
    residues_to_omit: str = "",
):
    """STAGE COMPILE_RESIDUE_LIST: per-pose list of residues within distance_cutoff of ligand + mutated."""
    B = poses_coords.shape[0]
    rec_xyz = np.array(complex_st.getXYZ(), dtype=np.float64)
    lig_set = set(int(x) for x in lig_atom_indices)
    add_set = {x.strip() for x in residues_to_add.split(",") if x.strip()}
    omit_set = {x.strip() for x in residues_to_omit.split(",") if x.strip()}
    mut_set = set(mutated_residues or [])

    residues = []
    for res in complex_st.residue:
        r_atoms = [a.index - 1 for a in res.atom if (a.index - 1) not in lig_set]
        if not r_atoms:
            continue
        residues.append((res, residue_label(res), np.array(r_atoms, dtype=np.int32)))

    per_pose_res = []
    for b in range(B):
        l_xyz = poses_coords[b, lig_atom_indices]
        active_labels = set()
        for res, lbl, r_atoms in residues:
            if lbl in omit_set:
                continue
            if lbl in add_set or lbl in mut_set:
                active_labels.add(lbl)
                continue
            r_xyz = rec_xyz[r_atoms]
            dmin = float(np.linalg.norm(r_xyz[:, None, :] - l_xyz[None, :, :], axis=-1).min())
            if dmin <= distance_cutoff:
                active_labels.add(lbl)
        per_pose_res.append(active_labels)
    return residues, per_pose_res


def run_prime_refinement_batch_gpu(
    full_apo_receptor,
    lig_st,
    docked_poses: list[dict],
    distance_cutoff: float = 5.0,
    mutated_residues: list[str] | None = None,
    residues_to_add: str = "",
    residues_to_omit: str = "",
    n_passes: int = 1,
    opls_version: str = "OPLS_2005",
    refine_backbone: bool = False,
    device_id: int = 0,
    membrane_spec=None,
    covalent_meta: dict | None = None,
):
    """STAGE COMPILE_RESIDUE_LIST + PRIME_REFINEMENT (SIDE_PRED + SITE_OPT) on CUDA.

    Note: Always starts from full_apo_receptor (restoring any Ala-trimmed sidechains before SIDE_PRED!).
    """
    B = len(docked_poses)
    if B == 0:
        return [], []

    # Build template complex (full receptor + ligand merged with chain Z, resnum 999)
    tmpl = full_apo_receptor.copy()
    n_rec = tmpl.atom_total
    lig_copy = lig_st.copy()
    for a in lig_copy.atom:
        a.chain = "Z"
        a.resnum = 999
    tmpl.extend(lig_copy)
    n_lig = lig_copy.atom_total
    if covalent_meta is not None:
        from cuda_ifd.stages.covalent import form_covalent_bond_in_complex
        tmpl = form_covalent_bond_in_complex(tmpl, n_rec, covalent_meta)
        n_rec = tmpl.atom_total - n_lig
    n_tot = tmpl.atom_total
    lig_indices = np.arange(n_rec, n_tot, dtype=np.int32)

    # Extract exact OPLS + VSGB force field ONCE for all B complexes!
    cff, _, _ = extract_opls_from_structure(tmpl, opls_version, assign_vsgb=True, membrane_spec=membrane_spec)

    # Assemble batch coordinates [B, n_tot, 3]
    base_xyz = np.array(tmpl.getXYZ(), dtype=np.float64)
    coords_batch = np.repeat(base_xyz[None, :, :], B, axis=0)
    for b, p in enumerate(docked_poses):
        coords_batch[b, n_rec:, :] = p["coords"]

    # COMPILE_RESIDUE_LIST
    residues, per_pose_res = compile_residue_list(
        tmpl, lig_indices, coords_batch,
        distance_cutoff=distance_cutoff,
        mutated_residues=mutated_residues,
        residues_to_add=residues_to_add,
        residues_to_omit=residues_to_omit,
    )

    # Build GPU SIDE_PRED rotamer library for union of active residues
    union_active = set().union(*per_pose_res)
    rot_table = load_molprobity_rotamers(max_rotamers_per_aa=20)
    res_specs = []
    flat_atom_idx = []
    flat_rot_coords = []
    flat_rot_priors = []
    active_res_labels = []

    for r_i, (res, lbl, r_atoms) in enumerate(residues):
        if lbl not in union_active:
            continue
        rname = res.pdbres.strip()
        if rname not in rot_table:
            continue
        chi_defs, rot_rows = rot_table[rname]
        sc_atoms, rot_xyz, priors = generate_residue_rotamer_coords(tmpl, res, chi_defs, rot_rows)
        if len(sc_atoms) == 0 or rot_xyz.shape[0] <= 1:
            continue
        res_specs.append(RotamerResidueSpec(
            res_id=r_i,
            n_rotamers=int(rot_xyz.shape[0]),
            n_atoms=int(len(sc_atoms)),
            atom_list_off=len(flat_atom_idx),
            coord_off=len(flat_rot_coords),
            prior_off=len(flat_rot_priors),
        ))
        flat_atom_idx.extend(sc_atoms)
        flat_rot_coords.extend(rot_xyz.reshape(-1).tolist())
        flat_rot_priors.extend(priors.tolist())
        active_res_labels.append(lbl)

    # Run Batched GPU SIDE_PRED (MolProbity rotamer coordinate descent)
    if res_specs:
        lib = load_lib()
        n_rot_res = len(res_specs)
        specs_arr = (RotamerResidueSpec * n_rot_res)(*res_specs)
        active_mat = np.zeros((B, n_rot_res), dtype=np.int32)
        for b in range(B):
            for ri, lbl in enumerate(active_res_labels):
                if lbl in per_pose_res[b]:
                    active_mat[b, ri] = 1
        atom_idx_np = np.ascontiguousarray(flat_atom_idx, dtype=np.int32)
        rot_coords_np = np.ascontiguousarray(flat_rot_coords, dtype=np.float64)
        rot_priors_np = np.ascontiguousarray(flat_rot_priors, dtype=np.float64)
        sel_out = np.zeros((B, n_rot_res), dtype=np.int32)
        cb_c = np.ascontiguousarray(coords_batch, dtype=np.float64)

        rc = lib.cuda_ifd_rotamer_pack_batch(
            int(B), int(n_tot), cff.atoms_arr,
            cff.excl_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cff.excl_atoms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if len(cff.excl_atoms) else None,
            int(len(cff.excl_atoms)),
            cb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(n_rot_res), specs_arr,
            active_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            atom_idx_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rot_coords_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rot_priors_np.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(max(2, n_passes + 1)), int(device_id),
            sel_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError(f"cuda_ifd_rotamer_pack_batch failed with {rc}")
        coords_batch = cb_c

    # Build mobile_mask for SITE_OPT: ligand + all atoms (or sidechains) of active residues
    mobile_batch = np.zeros((B, n_tot), dtype=np.int32)
    mobile_batch[:, n_rec:] = 1  # Ligand is always mobile in SITE_OPT
    common_mobile = np.zeros(n_tot, dtype=np.int32)
    for res, lbl, _r_atoms in residues:
        if lbl not in union_active:
            continue
        for a in res.atom:
            if refine_backbone or (a.pdbname.strip() not in {"N", "CA", "C", "O"}):
                common_mobile[a.index - 1] = 1
    mobile_batch[:, :n_rec] = common_mobile[None, :n_rec]

    # Run Batched GPU SITE_OPT (Fast GPU-resident FP32 FIRE + Final Exact FP64 OPLS + VSGB 2.1)
    min_coords, energies = cff.minimize_batch_gpu(
        coords_batch,
        mobile_batch=mobile_batch,
        max_iters=260,
        grad_tol=0.1,
        use_vsgb=1,
        nb_cutoff=40.0,
        device_id=device_id,
        fast=True,
    )

    refined_complexes = []
    for b in range(B):
        # Extract refined receptor and refined complex
        cplx_b = tmpl.copy()
        cplx_b.setXYZ(min_coords[b])
        rec_b = cplx_b.extract(list(range(1, n_rec + 1)))
        lig_b_coords = min_coords[b, n_rec:, :].copy()
        cplx_b.property["r_psp_Prime_Energy"] = float(energies[b]["total"])
        refined_complexes.append({
            "complex_st": cplx_b,
            "receptor_st": rec_b,
            "ligand_coords": lig_b_coords,
            "prime_energy": float(energies[b]["total"]),
            "energy_breakdown": energies[b],
            "initial_dock": docked_poses[b]["score"],
            "active_residues": sorted(per_pose_res[b]),
        })
    return refined_complexes, cff
