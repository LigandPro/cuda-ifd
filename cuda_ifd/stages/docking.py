"""STAGE GLIDE_DOCKING2 & INITIAL_DOCKING (Variants A-G + GPU RMSD clustering) on CUDA."""
import ctypes
from collections import deque
import numpy as np

from cuda_ifd.cuda_bridge import (
    DockConfig,
    DockPoseScore,
    GridSpec,
    LigandDockAtom,
    ReceptorGridAtom,
    RotatableBond,
    compute_pairwise_rmsd_gpu,
    load_lib,
)
from cuda_ifd.ff_extract import extract_opls_from_structure

METALS = {12, 20, 25, 26, 27, 28, 29, 30}  # Mg, Ca, Mn, Fe, Co, Ni, Cu, Zn

# Exact Extended IFD15 Variants A..G from ifd_driver.py:6986
EXTENDED_VARIANTS = {
    "A": {"recep_type": "complete", "recep_vscale": 1.0, "maescale": False, "lig_vscale": 0.8, "expanded": True,  "n_out": 20, "cluster": True},
    "B": {"recep_type": "complete", "recep_vscale": 1.0, "maescale": True,  "lig_vscale": 0.8, "expanded": True,  "n_out": 20, "cluster": True},
    "C": {"recep_type": "mutated",  "recep_vscale": 1.0, "maescale": False, "lig_vscale": 0.8, "expanded": True,  "n_out": 20, "cluster": True},
    "D": {"recep_type": "mutated",  "recep_vscale": 0.7, "maescale": False, "lig_vscale": 0.5, "expanded": True,  "n_out": 20, "cluster": True},
    "E": {"recep_type": "complete", "recep_vscale": 1.0, "maescale": False, "lig_vscale": 0.8, "expanded": False, "n_out": 15, "cluster": False},
    "F": {"recep_type": "mutated",  "recep_vscale": 1.0, "maescale": False, "lig_vscale": 0.8, "expanded": False, "n_out": 15, "cluster": False},
    "G": {"recep_type": "mutated",  "recep_vscale": 0.7, "maescale": False, "lig_vscale": 0.5, "expanded": False, "n_out": 15, "cluster": False},
}


def _classify_atom_features(st):
    """Classify H-bond role, donor-H unit vectors, and lipophilic weights for every atom."""
    n = st.atom_total
    hbond_role = np.zeros(n, dtype=np.int32)
    lipo = np.zeros(n, dtype=np.float32)
    hdir = np.zeros((n, 3), dtype=np.float32)

    for a in st.atom:
        i = a.index - 1
        anum = a.atomic_number
        if anum in METALS:
            hbond_role[i] = 4
            continue
        if anum == 1:
            for nbr in a.bonded_atoms:
                if nbr.atomic_number in (7, 8, 16):
                    hbond_role[i] = 1  # Polar H donor
                    v = np.array([a.x - nbr.x, a.y - nbr.y, a.z - nbr.z], dtype=np.float32)
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-4:
                        hdir[i] = v / vn
                    break
        elif anum in (7, 8):
            # Acceptor if it has lone pairs (O always; N unless quaternary with 4 bonds)
            is_acc = (anum == 8) or (len(list(a.bonded_atoms)) < 4)
            if is_acc:
                hbond_role[i] = 2
        elif anum == 6:
            # Lipophilic carbon if not bonded to 2+ polar heteroatoms
            polar_nbrs = sum(1 for nbr in a.bonded_atoms if nbr.atomic_number in (7, 8))
            if polar_nbrs == 0:
                lipo[i] = 1.0
            elif polar_nbrs == 1:
                lipo[i] = 0.4
        elif anum in (16, 17, 35, 53):
            lipo[i] = 0.8
    return hbond_role, lipo, hdir


def _find_rotatable_bonds(lig_st):
    """Find acyclic non-terminal single rotatable bonds and downstream atom masks."""
    n = lig_st.atom_total
    adj = [[] for _ in range(n)]
    edges = []
    for b in lig_st.bond:
        u = b.atom1.index - 1
        v = b.atom2.index - 1
        adj[u].append((v, b.order))
        adj[v].append((u, b.order))
        if u < v and b.order == 1:
            edges.append((u, v))

    # Find ring bonds via cycle check (DFS removing edge)
    rot_bonds = []
    rot_atom_lists = []
    for u, v in edges:
        au, av = lig_st.atom[u + 1], lig_st.atom[v + 1]
        # Skip bonds to H or terminal atoms (degree <= 1 heavy atoms)
        if au.atomic_number == 1 or av.atomic_number == 1:
            continue
        heavy_deg_u = sum(1 for nbr, _ in adj[u] if lig_st.atom[nbr + 1].atomic_number > 1)
        heavy_deg_v = sum(1 for nbr, _ in adj[v] if lig_st.atom[nbr + 1].atomic_number > 1)
        if heavy_deg_u <= 1 or heavy_deg_v <= 1:
            continue
        # Skip amide C-N partial double bonds
        if {au.atomic_number, av.atomic_number} == {6, 7}:
            c_idx = u if au.atomic_number == 6 else v
            if any(lig_st.atom[nbr + 1].atomic_number == 8 and order == 2 for nbr, order in adj[c_idx]):
                continue
        # BFS from v without edge (u, v): if u is reached, bond is in a ring
        visited = {v}
        q = deque([v])
        in_ring = False
        while q:
            curr = q.popleft()
            for nbr, _ in adj[curr]:
                if (curr == v and nbr == u) or (curr == u and nbr == v):
                    continue
                if nbr == u:
                    in_ring = True
                    break
                if nbr not in visited:
                    visited.add(nbr)
                    q.append(nbr)
            if in_ring:
                break
        if in_ring:
            continue
        # Rotate the smaller branch
        comp_v = sorted(visited - {v})
        comp_u = sorted(set(range(n)) - visited - {u})
        if len(comp_v) <= len(comp_u):
            a_start, a_end, branch = u, v, comp_v
        else:
            a_start, a_end, branch = v, u, comp_u
        if not branch:
            continue
        rot_bonds.append((a_start, a_end, len(rot_atom_lists), len(branch)))
        rot_atom_lists.extend(branch)
        if len(rot_bonds) >= 32:
            break
    return rot_bonds, rot_atom_lists


def build_receptor_grid_atoms(rec_st, rec_cff, per_atom_scale=None, coords_override=None):
    coords = coords_override if coords_override is not None else np.array(rec_st.getXYZ(), dtype=np.float64)
    hb, lipo, hdir = _classify_atom_features(rec_st)
    n = rec_st.atom_total
    arr = (ReceptorGridAtom * n)()
    for i in range(n):
        na = rec_cff.atoms_arr[i]
        vs = float(per_atom_scale[i]) if per_atom_scale is not None else 1.0
        arr[i] = ReceptorGridAtom(
            x=float(coords[i, 0]), y=float(coords[i, 1]), z=float(coords[i, 2]),
            sigma=float(na.sigma), epsilon=float(na.epsilon), charge=float(na.charge),
            atom_vscale=vs, hbond_role=int(hb[i]), lipo_weight=float(lipo[i]),
            hx=float(hdir[i, 0]), hy=float(hdir[i, 1]), hz=float(hdir[i, 2]),
        )
    return arr


def build_ligand_dock_data(lig_st, lig_cff):
    coords = np.array(lig_st.getXYZ(), dtype=np.float64)
    com = coords.mean(axis=0)
    local = coords - com
    hb, lipo, _ = _classify_atom_features(lig_st)
    n = lig_st.atom_total
    arr = (LigandDockAtom * n)()
    for i in range(n):
        na = lig_cff.atoms_arr[i]
        arr[i] = LigandDockAtom(
            x0=float(local[i, 0]), y0=float(local[i, 1]), z0=float(local[i, 2]),
            sigma=float(na.sigma), epsilon=float(na.epsilon), charge=float(na.charge),
            vdw_scale=1.0, hbond_role=int(hb[i]), lipo_weight=float(lipo[i]),
            is_heavy=1 if lig_st.atom[i + 1].atomic_number > 1 else 0,
        )
    rot_bonds, rot_lists = _find_rotatable_bonds(lig_st)
    rb_arr = (RotatableBond * max(1, len(rot_bonds)))()
    for idx, (a, b, off, ln) in enumerate(rot_bonds):
        rb_arr[idx] = RotatableBond(atom_a=a, atom_b=b, mask_offset=off, mask_len=ln)
    rl_arr = np.ascontiguousarray(rot_lists if rot_lists else [0], dtype=np.int32)
    return arr, len(rot_bonds), rb_arr, rl_arr, len(rot_lists), com


def run_glide_docking_batch_gpu(
    receptors_st: list,
    receptors_cff: list,
    box_centers: list[np.ndarray],
    lig_st,
    lig_cff,
    inner_box: float = 10.0,
    outer_box: float = 28.0,
    grid_spacing: float = 0.5,
    recep_vscale: float = 0.50,
    recep_ccut: float = 0.25,
    lig_vscale: float = 0.50,
    lig_ccut: float = 0.15,
    cv_cutoff: float = 100.0,
    n_out_poses: int = 20,
    n_init_poses: int = 4096,
    n_refine_poses: int = 256,
    min_steps: int = 80,
    rmsd_dedup: float = 0.6,
    per_atom_scales: list | None = None,
    use_per_atom_scale: bool = False,
    seed: int = 42,
    device_id: int = 3,
):
    """Run batched GPU 3D GridGen + Soft/Hard Docking + Torsion BFGS + Glide-SP Scoring."""
    B = len(receptors_st)
    n_rec = receptors_st[0].atom_total
    n_lig = lig_st.atom_total
    lib = load_lib()

    # Build contiguous ReceptorGridAtom array [B * n_rec]
    rec_flat = (ReceptorGridAtom * (B * n_rec))()
    specs = (GridSpec * B)()
    cfgs = (DockConfig * B)()

    n_grid = int(round(outer_box / grid_spacing)) + 1
    half_outer = 0.5 * (n_grid - 1) * grid_spacing

    lig_arr, n_rot, rb_arr, rl_arr, n_rot_tot, _ = build_ligand_dock_data(lig_st, lig_cff)

    for b in range(B):
        ps = per_atom_scales[b] if per_atom_scales is not None else None
        r_arr = build_receptor_grid_atoms(receptors_st[b], receptors_cff[b], per_atom_scale=ps)
        for i in range(n_rec):
            rec_flat[b * n_rec + i] = r_arr[i]

        cx, cy, cz = [float(v) for v in box_centers[b]]
        specs[b] = GridSpec(
            origin_x=cx - half_outer, origin_y=cy - half_outer, origin_z=cz - half_outer,
            spacing=float(grid_spacing), nx=n_grid, ny=n_grid, nz=n_grid,
            recep_vscale=float(recep_vscale), recep_ccut=float(recep_ccut),
            use_per_atom_scale=1 if use_per_atom_scale else 0,
            cv_cutoff=float(cv_cutoff),
        )
        cfgs[b] = DockConfig(
            inner_cx=cx, inner_cy=cy, inner_cz=cz,
            inner_half_x=0.5 * inner_box, inner_half_y=0.5 * inner_box, inner_half_z=0.5 * inner_box,
            lig_vscale=float(lig_vscale), lig_ccut=float(lig_ccut), cv_cutoff=float(cv_cutoff),
            n_init_poses=int(n_init_poses), n_refine_poses=int(n_refine_poses),
            n_out_poses=int(n_out_poses), min_steps=int(min_steps),
            rmsd_dedup=float(rmsd_dedup), n_rotatable_penalty=int(n_rot),
            seed=int(seed + b * 97), device_id=int(device_id),
        )

    out_coords = np.zeros((B, n_out_poses, n_lig, 3), dtype=np.float64)
    out_scores = (DockPoseScore * (B * n_out_poses))()
    out_counts = np.zeros(B, dtype=np.int32)

    rc = lib.cuda_ifd_dock_ligand_batch(
        int(B), int(n_rec), rec_flat, specs,
        int(n_lig), lig_arr,
        int(n_rot), rb_arr if n_rot > 0 else None,
        rl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if n_rot_tot > 0 else None, int(n_rot_tot),
        int(len(lig_cff.excl_atoms)),
        lig_cff.excl_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        lig_cff.excl_atoms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if len(lig_cff.excl_atoms) else None,
        cfgs,
        out_coords.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_scores,
        out_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_ifd_dock_ligand_batch failed with {rc}")

    results = []
    for b in range(B):
        cnt = int(out_counts[b])
        poses_b = []
        for p in range(cnt):
            poses_b.append({
                "coords": out_coords[b, p].copy(),
                "score": out_scores[b * n_out_poses + p].to_dict(),
            })
        results.append(poses_b)
    return results


def cluster_poses_gpu(poses: list[dict], lig_st, max_rmsd: float = 1.5, max_keep: int = 80, device_id: int = 3) -> list[dict]:
    """Leader clustering on GPU pairwise heavy-atom RMSD matrix (matching Extended IFD A-D clustering)."""
    if len(poses) <= 1:
        return poses[:max_keep]
    heavy = np.array([i for i, a in enumerate(lig_st.atom) if a.atomic_number > 1], dtype=np.int32)
    # Sort by Emodel ascending
    ordered = sorted(poses, key=lambda x: x["score"]["emodel"])
    heavy_xyz = np.stack([p["coords"][heavy] for p in ordered], axis=0)
    rmsd_mat = compute_pairwise_rmsd_gpu(heavy_xyz, device_id=device_id)

    kept_indices = []
    for i in range(len(ordered)):
        if len(kept_indices) >= max_keep:
            break
        if all(rmsd_mat[i, k] >= max_rmsd for k in kept_indices):
            kept_indices.append(i)
    return [ordered[i] for i in kept_indices]


def run_extended_initial_docking_gpu(
    apo_complete,
    apo_mutated,
    per_atom_scale,
    box_center: np.ndarray,
    lig_st,
    lig_cff,
    variants: list[str],
    inner_box: float = 10.0,
    opls_version: str = "OPLS_2005",
    max_total_poses: int = 80,
    device_id: int = 3,
):
    """STAGE INITIAL_DOCKING (Extended IFD15): runs Variants A..G on GPU and clusters A-D poses."""
    cff_comp, _, _ = extract_opls_from_structure(apo_complete, opls_version, assign_vsgb=False)
    cff_mut, _, _ = extract_opls_from_structure(apo_mutated, opls_version, assign_vsgb=False)

    to_cluster = []
    direct_keep = []
    for idx, v in enumerate(variants):
        v = v.strip().upper()
        if v not in EXTENDED_VARIANTS:
            continue
        vc = EXTENDED_VARIANTS[v]
        rec_st = apo_complete if vc["recep_type"] == "complete" else apo_mutated
        rec_cff = cff_comp if vc["recep_type"] == "complete" else cff_mut
        ps = [per_atom_scale] if vc["maescale"] else None
        n_init = 6144 if vc["expanded"] else 3072
        res = run_glide_docking_batch_gpu(
            [rec_st], [rec_cff], [box_center], lig_st, lig_cff,
            inner_box=inner_box, outer_box=28.0,
            recep_vscale=vc["recep_vscale"], recep_ccut=0.25,
            lig_vscale=vc["lig_vscale"], lig_ccut=0.15,
            cv_cutoff=100.0, n_out_poses=vc["n_out"],
            n_init_poses=n_init, n_refine_poses=256, min_steps=80,
            rmsd_dedup=0.5, per_atom_scales=ps, use_per_atom_scale=vc["maescale"],
            seed=100 + idx * 31, device_id=device_id,
        )[0]
        for item in res:
            item["variant"] = v
        if vc["cluster"]:
            to_cluster.extend(res)
        else:
            direct_keep.extend(res)

    clustered = cluster_poses_gpu(to_cluster, lig_st, max_rmsd=1.2, max_keep=max_total_poses // 2, device_id=device_id)
    combined = cluster_poses_gpu(clustered + direct_keep, lig_st, max_rmsd=0.8, max_keep=max_total_poses, device_id=device_id)
    return combined
