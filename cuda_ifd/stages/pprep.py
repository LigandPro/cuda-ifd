"""STAGE PPREP: Heavy-atom restrained minimization to RMSD cap (default 0.18 A) on GPU."""
import numpy as np
from cuda_ifd.ff_extract import extract_opls_from_structure


def run_pprep_stage(receptor_st, rmsd_limit: float = 0.18, opls_version: str = "OPLS_2005", device_id: int = 3):
    st = receptor_st.copy()
    coords = np.array(st.getXYZ(), dtype=np.float64)
    heavy_mask = np.array([1 if a.atomic_number > 1 else 0 for a in st.atom], dtype=np.int32)
    mobile_mask = np.ones(st.atom_total, dtype=np.int32)

    cff, _, _ = extract_opls_from_structure(st, opls_version, assign_vsgb=True)
    min_coords, energies = cff.minimize_batch_gpu(
        coords[None, :, :],
        mobile_batch=mobile_mask[None, :],
        ref_batch=coords[None, :, :],
        heavy_mask=heavy_mask,
        max_iters=120,
        grad_tol=0.05,
        rmsd_limit=rmsd_limit,
        restraint_k=25.0,
        use_vsgb=1,
        nb_cutoff=14.0,
        device_id=device_id,
        fast=True,
    )
    out_xyz = min_coords[0]
    heavy_rmsd = float(np.sqrt(np.mean(np.sum((out_xyz[heavy_mask == 1] - coords[heavy_mask == 1]) ** 2, axis=1))))
    st.setXYZ(out_xyz)
    return st, {"energy": energies[0]["total"], "heavy_rmsd": heavy_rmsd}
