"""Verify exact GPU OPLS energy & force parity vs Schrodinger mmffld, plus VSGB FD gradients and batched L-BFGS speed."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, "/home/nikolenko/work/Projects/cuda-ifd")

from schrodinger import structure
from cuda_ifd.ff_extract import extract_opls_from_structure
from cuda_ifd.cuda_bridge import compute_sasa_gpu

EXP = "/home/nikolenko/work/Experiments/cuda-ifd/2026-11/ref_tutorial"
DEVICE_ID = 3  # Idle RTX 4090


def check_structure(label: str, path: str):
    st = structure.StructureReader.read(path)
    coords = np.array(st.getXYZ(), dtype=np.float64)
    cff, e_ref, f_ref = extract_opls_from_structure(st, "OPLS_2005", assign_vsgb=True)

    # Warmup + timed GPU eval
    e_gpu, f_gpu = cff.eval_gpu(coords, use_vsgb=0, nb_cutoff=0.0, device_id=DEVICE_ID)
    t0 = time.perf_counter()
    e_gpu, f_gpu = cff.eval_gpu(coords, use_vsgb=0, nb_cutoff=0.0, device_id=DEVICE_ID)
    t_gpu_ms = (time.perf_counter() - t0) * 1e3

    print(f"\n=== {label} ({st.atom_total} atoms) [GPU eval: {t_gpu_ms:.2f} ms] ===")
    pairs = [
        ("stretch",  e_gpu["stretch"],  e_ref[1]),
        ("bend",     e_gpu["bend"],     e_ref[2]),
        ("torsion",  e_gpu["torsion"],  e_ref[3]),
        ("improper", e_gpu["improper"], e_ref[4]),
        ("vdw14",    e_gpu["vdw14"],    e_ref[5]),
        ("elec14",   e_gpu["elec14"],   e_ref[6]),
        ("vdw",      e_gpu["vdw"],      e_ref[7]),
        ("elec",     e_gpu["elec"],     e_ref[8]),
        ("TOTAL",    e_gpu["total"],    e_ref[0]),
    ]
    max_e_err = 0.0
    for name, gv, rv in pairs:
        diff = abs(gv - rv)
        max_e_err = max(max_e_err, diff)
        print(f"  {name:10s}: GPU={gv:16.9f}  mmffld={rv:16.9f}  |diff|={diff:.3e}")

    f_diff = np.abs(f_gpu - f_ref)
    max_f_err = float(f_diff.max())
    rms_f_err = float(np.sqrt(np.mean((f_gpu - f_ref) ** 2)))
    print(f"  FORCES ({f_gpu.size} components): max |diff|={max_f_err:.3e}, RMS diff={rms_f_err:.3e}")
    assert max_e_err < 1e-6, f"Energy mismatch on {label}: {max_e_err}"
    assert max_f_err < 1e-5, f"Force mismatch on {label}: {max_f_err}"
    return st, coords, cff


def check_vsgb_fd(label: str, coords: np.ndarray, cff):
    e_vsgb, f_vsgb = cff.eval_gpu(coords, use_vsgb=1, nb_cutoff=0.0, device_id=DEVICE_ID)
    print(f"\n=== VSGB 2.1 Finite-Difference Force Check on {label} ===")
    print(f"  E_total={e_vsgb['total']:.6f}  E_gb={e_vsgb['gb_solv']:.6f}  E_np={e_vsgb['np_solv']:.6f}")
    eps = 1e-6
    max_fd_err = 0.0
    # Check 6 representative atoms x 3 coords = 18 components
    for ai in [0, 1, 5, 10, 20, min(50, len(coords) - 1)]:
        for d in range(3):
            c_p = coords.copy(); c_p[ai, d] += eps
            c_m = coords.copy(); c_m[ai, d] -= eps
            ep, _ = cff.eval_gpu(c_p, use_vsgb=1, nb_cutoff=0.0, device_id=DEVICE_ID)
            em, _ = cff.eval_gpu(c_m, use_vsgb=1, nb_cutoff=0.0, device_id=DEVICE_ID)
            f_fd = -(ep["total"] - em["total"]) / (2.0 * eps)
            err = abs(f_vsgb[ai, d] - f_fd)
            max_fd_err = max(max_fd_err, err)
    print(f"  VSGB analytic vs FD max |err| = {max_fd_err:.3e}")
    assert max_fd_err < 1e-4, f"VSGB FD gradient mismatch: {max_fd_err}"


def check_batched_minimization(st, coords, cff):
    B = 20
    # Simulate 20 active-site complexes (300 mobile atoms near ligand HMD :400)
    rng = np.random.default_rng(42)
    coords_batch = np.repeat(coords[None, :, :], B, axis=0)
    # Find atoms near residue 400 (HMD)
    hmd_xyz = np.array([[a.x, a.y, a.z] for a in st.atom if a.resnum == 400])
    dists = np.linalg.norm(coords[:, None, :] - hmd_xyz[None, :, :], axis=-1).min(axis=1)
    mobile = (dists <= 5.0).astype(np.int32)
    mobile_batch = np.repeat(mobile[None, :], B, axis=0)
    # Perturb mobile atoms slightly to create 20 distinct complexes
    for b in range(B):
        coords_batch[b, mobile == 1] += rng.normal(0.0, 0.12, size=(int(mobile.sum()), 3))

    t0 = time.perf_counter()
    min_coords, energies = cff.minimize_batch_gpu(
        coords_batch,
        mobile_batch=mobile_batch,
        max_iters=80,
        grad_tol=0.1,
        use_vsgb=1,
        nb_cutoff=14.0,
        device_id=DEVICE_ID,
    )
    dt = time.perf_counter() - t0
    e0, _ = cff.eval_gpu(coords_batch[0], use_vsgb=1, nb_cutoff=14.0, device_id=DEVICE_ID)
    print(f"\n=== Batched Active-Site L-BFGS (B={B} complexes, {st.atom_total} atoms, {int(mobile.sum())} mobile, OPLS+VSGB) ===")
    print(f"  Wall time for ALL {B} complexes: {dt:.3f} s ({dt/B*1000:.1f} ms/complex)")
    print(f"  Complex 0 energy: {e0['total']:.2f} -> {energies[0]['total']:.2f} kcal/mol")
    assert energies[0]["total"] < e0["total"]


def check_sasa(st, coords):
    radii = np.array([1.7 if a.atomic_number == 6 else 1.55 if a.atomic_number == 7 else 1.5 if a.atomic_number == 8 else 1.8 if a.atomic_number == 16 else 1.2 for a in st.atom], dtype=np.float64)
    t0 = time.perf_counter()
    sasa = compute_sasa_gpu(coords, radii, probe_radius=1.4, n_sphere_points=92, device_id=DEVICE_ID)
    dt = (time.perf_counter() - t0) * 1e3
    print(f"\n=== GPU Shrake-Rupley SASA ({st.atom_total} atoms) ===")
    print(f"  Total SASA = {sasa.sum():.2f} A^2 in {dt:.2f} ms")
    assert sasa.sum() > 1000.0


if __name__ == "__main__":
    _, lig_c, lig_ff = check_structure("IFD_ligand (staurosporine)", f"{EXP}/IFD_ligand.mae")
    check_vsgb_fd("IFD_ligand", lig_c, lig_ff)
    rec_st, rec_c, rec_ff = check_structure("IFD_receptor (CDK2-frag)", f"{EXP}/IFD_receptor.mae")
    check_sasa(rec_st, rec_c)
    check_batched_minimization(rec_st, rec_c, rec_ff)
    print("\nALL PHASE-1 GPU PARITY & SPEED TESTS PASSED!")
