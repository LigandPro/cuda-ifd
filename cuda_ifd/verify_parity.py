"""Comprehensive stage-by-stage parity & speedup verifier: CUDA-IFD vs Schrodinger 2026-2 IFD."""
import csv
import glob
import os
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/nikolenko/work/Projects/cuda-ifd")

from schrodinger import structure
from cuda_ifd.ff_extract import extract_opls_from_structure
from cuda_ifd.stages.pipeline import run_ifd_pipeline
from cuda_ifd.stages.docking import run_glide_docking_batch_gpu
from cuda_ifd.stages.flex_trim import parse_binding_site_coords, residue_label

EXP = Path("/home/nikolenko/work/Experiments/cuda-ifd/2026-11/ref_tutorial")
GPU = 3


def section(title: str):
    print(f"\n{'='*72}\n{title}\n{'='*72}")


def verify_opls_exact():
    section("1. EXACT OPLS KERNEL PARITY (GPU vs mmffld_getEnergyForce)")
    for label, path in [("IFD_ligand (62 atoms)", EXP / "IFD_ligand.mae"),
                        ("IFD_receptor (2322 atoms)", EXP / "IFD_receptor.mae")]:
        st = structure.StructureReader.read(str(path))
        coords = np.array(st.getXYZ(), dtype=np.float64)
        cff, e_ref, f_ref = extract_opls_from_structure(st, "OPLS_2005", assign_vsgb=False)
        e_gpu, f_gpu = cff.eval_gpu(coords, use_vsgb=0, nb_cutoff=0.0, device_id=GPU)
        de = abs(e_gpu["total"] - e_ref[0])
        df = float(np.abs(f_gpu - f_ref).max())
        print(f"  {label:28s}: |dE_total|={de:.3e} kcal/mol  max|dF|={df:.3e} kcal/(mol*A)")
        assert de < 1e-8 and df < 1e-8


def verify_residue_list_parity():
    section("2. COMPILE_RESIDUE_LIST PARITY (5.0 A cutoff vs Schrodinger)")
    p_inp = EXP / "std_ifd_opls2005/std_ifd_opls2005_workdir/prime_active_site_optimization_dir/IFD_prime_ref_stage.subjob00001.inp"
    p_mae = EXP / "std_ifd_opls2005/std_ifd_opls2005_workdir/prime_active_site_optimization_dir/IFD_prime_ref_stage.subjob00001.maegz"
    if not p_mae.exists():
        print("  (skipping: ref subjob00001 missing)")
        return
    st = structure.StructureReader.read(str(p_mae))
    ref_res = set()
    if p_inp.exists():
        for line in p_inp.read_text().splitlines():
            if line.strip().startswith("RESIDUE_"):
                ref_res.add(line.strip().split()[1])
    for a in st.atom:
        if a.property.get("i_psp_refine_sc") == 1:
            ref_res.add(residue_label(a.getResidue()))
    lig_xyz = np.array([[a.x, a.y, a.z] for a in st.atom if a.chain == "Z" and a.resnum == 999])
    our_res = set()
    for res in st.residue:
        if res.chain == "Z" and res.resnum == 999:
            continue
        r_xyz = np.array([[a.x, a.y, a.z] for a in res.atom])
        if float(np.linalg.norm(r_xyz[:, None, :] - lig_xyz[None, :, :], axis=-1).min()) <= 5.0:
            our_res.add(residue_label(res))
    exact_match = (ref_res == our_res)
    print(f"  Ref residues ({len(ref_res)}): {sorted(ref_res)}")
    print(f"  Our residues ({len(our_res)}): {sorted(our_res)}")
    print(f"  EXACT SET EQUALITY: {exact_match} (sym_diff={sorted(ref_res ^ our_res)})")


def verify_docking_parity():
    section("3. GLIDE_DOCKING2 PARITY (Hopf SO(3) + Exact-Atom Polish vs Glide SP)")
    pv_path = EXP / "std_ifd_opls2005/std_ifd_opls2005_workdir/glide_docking_dir/IFD_receptor-1_ref-trim_pv.maegz"
    pv = list(structure.StructureReader(str(pv_path)))
    ref_rec, ref_poses = pv[0], pv[1:]
    lig_init = structure.StructureReader.read(str(EXP / "IFD_ligand.mae"))
    rec_orig = structure.StructureReader.read(str(EXP / "IFD_receptor.mae"))
    box_center = parse_binding_site_coords(rec_orig, "ligand :400")[0].mean(axis=0)
    heavy = np.array([a.atomic_number > 1 for a in lig_init.atom])

    rec_cff, _, _ = extract_opls_from_structure(ref_rec, "OPLS_2005", assign_vsgb=False)
    lig_cff, _, _ = extract_opls_from_structure(lig_init, "OPLS_2005", assign_vsgb=False)

    t0 = time.perf_counter()
    gpu_poses = run_glide_docking_batch_gpu(
        [ref_rec], [rec_cff], [box_center], lig_init, lig_cff,
        inner_box=10.0, outer_box=28.0, recep_vscale=0.5, recep_ccut=0.25,
        lig_vscale=0.5, lig_ccut=0.15, cv_cutoff=100.0, n_out_poses=20,
        n_init_poses=65536, n_refine_poses=768, min_steps=120, rmsd_dedup=0.6, device_id=GPU
    )[0]
    dt = time.perf_counter() - t0
    print(f"  GPU Initial Docking (65536 init -> 768 refine -> 20 out): {dt:.2f} s (vs Schrodinger CPU 94.0 s -> {94.0/dt:.1f}x speedup!)")
    for i, gp in enumerate(gpu_poses[:5], 1):
        s = gp["score"]; c = gp["coords"][heavy]
        rmsds_top5 = [float(np.sqrt(np.mean(np.sum((c - np.array(sp.getXYZ())[heavy])**2, axis=1)))) for sp in ref_poses[:5]]
        rmsds_all = [float(np.sqrt(np.mean(np.sum((c - np.array(sp.getXYZ())[heavy])**2, axis=1)))) for sp in ref_poses]
        print(f"    GPU #{i}: gscore={s['gscore']:6.2f} emodel={s['emodel']:7.2f} evdw={s['evdw']:6.2f} ecoul={s['ecoul']:6.2f} hb={s['ehbond']:5.2f} | minRMSD_top5={min(rmsds_top5):.2f}A  minRMSD_20={min(rmsds_all):.2f}A")
    best_top1 = min(float(np.sqrt(np.mean(np.sum((gp["coords"][heavy] - np.array(ref_poses[0].getXYZ())[heavy])**2, axis=1)))) for gp in gpu_poses)
    best_any = min(float(np.sqrt(np.mean(np.sum((gp["coords"][heavy] - np.array(sp.getXYZ())[heavy])**2, axis=1)))) for gp in gpu_poses for sp in ref_poses)
    print(f"  Best RMSD across 20 GPU poses to Ref #1: {best_top1:.2f} A | to any of 20 Ref poses: {best_any:.2f} A")


def verify_end_to_end():
    section("4. END-TO-END STANDARD IFD & EXTENDED IFD BENCHMARK")
    res_std = run_ifd_pipeline(str(EXP / "std_ifd_opls2005/std_ifd_opls2005.inp"), out_dir=str(EXP / "cuda_std_out"), device_id=GPU, opls_override="OPLS_2005")
    print(f"\nCUDA Standard IFD completed in {res_std['total_time_s']:.2f} s ({len(res_std['records'])} final poses):")
    for nm, dt, info in res_std["stage_timings"]:
        print(f"  {nm:24s} {dt:7.3f} s   {info}")
    for i, r in enumerate(res_std["records"][:5], 1):
        print(f"  STD #{i}: IFD={r['r_psp_IFDScore']:9.3f}  GScore={r['r_i_glide_gscore']:7.3f}  PrimeE={r['r_psp_Prime_Energy']:9.2f}  Ecoul={r['r_i_glide_ecoul']:7.3f}")

    res_ext = run_ifd_pipeline(str(EXP / "ext_ifd_opls2005/ext_ifd_opls2005.inp"), out_dir=str(EXP / "cuda_ext_out"), device_id=GPU, opls_override="OPLS_2005")
    print(f"\nCUDA Extended IFD completed in {res_ext['total_time_s']:.2f} s ({len(res_ext['records'])} final poses):")
    for nm, dt, info in res_ext["stage_timings"]:
        print(f"  {nm:24s} {dt:7.3f} s   {info}")
    for i, r in enumerate(res_ext["records"][:5], 1):
        print(f"  EXT #{i}: IFD={r['r_psp_IFDScore']:9.3f}  GScore={r['r_i_glide_gscore']:7.3f}  PrimeE={r['r_psp_Prime_Energy']:9.2f}  Ecoul={r['r_i_glide_ecoul']:7.3f}")

    # Verify report.csv & -out.maegz structural integrity
    for lbl, out_dir, stem in [("STD", EXP / "cuda_std_out", "std_ifd_opls2005"),
                               ("EXT", EXP / "cuda_ext_out", "ext_ifd_opls2005")]:
        csv_p = out_dir / "report.csv"
        mae_p = out_dir / f"{stem}-out.maegz"
        rows = list(csv.reader(csv_p.open()))
        sts = list(structure.StructureReader(str(mae_p)))
        print(f"  Artifact check [{lbl}]: report.csv header={rows[0]} rows={len(rows)-1} | {mae_p.name} entries={len(sts)}")
        assert len(rows) - 1 == len(sts) > 0


if __name__ == "__main__":
    verify_opls_exact()
    verify_residue_list_parity()
    verify_docking_parity()
    verify_end_to_end()

    # Direct comparison against completed Schrodinger 2026-2 std_ifd_opls2005-out.maegz!
    ref_out = EXP / "std_ifd_opls2005/std_ifd_opls2005-out.maegz"
    ref_csv = EXP / "std_ifd_opls2005/report.csv"
    if ref_out.exists() and ref_csv.exists():
        section("5. FINAL OUTPUT PARITY: CUDA-IFD vs SCHRODINGER 2026-2 std_ifd_opls2005-out.maegz")
        ref_sts = list(structure.StructureReader(str(ref_out)))
        our_sts = list(structure.StructureReader(str(EXP / "cuda_std_out/std_ifd_opls2005-out.maegz")))
        ref_rows = list(csv.reader(ref_csv.open()))
        our_rows = list(csv.reader((EXP / "cuda_std_out/report.csv").open()))
        print(f"  report.csv header exact byte match: {ref_rows[0] == our_rows[0]} -> {our_rows[0]}")
        # Compare best IFDScore, Prime_Energy, and final ligand heavy-atom RMSD
        ref_best_ifd = min(float(r[2]) for r in ref_rows[1:])
        our_best_ifd = min(float(r[2]) for r in our_rows[1:])
        ref_best_pe = min(float(r[4]) for r in ref_rows[1:])
        our_best_pe = min(float(r[4]) for r in our_rows[1:])
        print(f"  Best IFDScore   : Ref={ref_best_ifd:.3f}  CUDA={our_best_ifd:.3f}")
        print(f"  Best PrimeEnergy: Ref={ref_best_pe:.2f}  CUDA={our_best_pe:.2f}")
        # Extract ligand heavy atoms (chain Z resnum 999) from both final outputs
        def get_lig_hvy(st):
            return np.array([[a.x, a.y, a.z] for a in st.atom if a.chain == "Z" and a.resnum == 999 and a.atomic_number > 1])
        ref_ligs = [get_lig_hvy(s) for s in ref_sts if len(get_lig_hvy(s)) > 0]
        our_ligs = [get_lig_hvy(s) for s in our_sts if len(get_lig_hvy(s)) > 0]
        if ref_ligs and our_ligs:
            for oi, ol in enumerate(our_ligs, 1):
                rmsds = [float(np.sqrt(np.mean(np.sum((ol - rl)**2, axis=1)))) for rl in ref_ligs]
                print(f"  CUDA final pose #{oi}: min heavy RMSD to Schrodinger final poses = {min(rmsds):.2f} A")

    print("\nALL VERIFICATION CHECKS COMPLETED!")
