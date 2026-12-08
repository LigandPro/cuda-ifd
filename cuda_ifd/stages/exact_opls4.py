"""Official Schrodinger OPLS4 exact scoring module (sanctioned prime ENERGY & glide mininplace).

Runs GPU-refined complexes through the local licensed $SCHRODINGER/prime (PRIME_TYPE ENERGY)
and $SCHRODINGER/glide (gridgen + mininplace) in parallel across CPU workers so r_psp_Prime_Energy,
r_i_glide_gscore, and r_psp_IFDScore match Schrodinger's official OPLS4 engine to ~1e-5 kcal/mol
without bypassing any license controls.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

from schrodinger import structure
from cuda_ifd.ff_extract import find_schrodinger_root


def _default_workers(requested: int | None = None) -> int:
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    avail = int(slurm_cpus) if (slurm_cpus and slurm_cpus.isdigit()) else (os.cpu_count() or 4)
    if requested and requested > 0:
        return max(1, min(requested, avail))
    return max(1, min(8, avail))


def _schrodinger_env(root: str) -> dict[str, str]:
    env = dict(os.environ)
    env["SCHRODINGER"] = root
    env.setdefault("SCHRODINGER_FEATURE_FLAGS", "-JOB_SERVER")
    return env


def _eval_single_prime_energy(
    complex_st,
    opls_version: str,
    use_membrane: bool,
    membrane_params: dict | None,
    schrod_root: str,
) -> float | None:
    prime_bin = Path(schrod_root) / "prime"
    if not prime_bin.exists():
        return None
    with tempfile.TemporaryDirectory(prefix="cuda_ifd_prime_") as td:
        td_p = Path(td)
        st_path = td_p / "cplx.mae"
        complex_st.write(str(st_path))
        lines = [
            f"STRUCT_FILE {st_path}",
            "PRIME_TYPE ENERGY",
            f"OPLS_VERSION {opls_version}",
            f"USE_MEMBRANE {'yes' if use_membrane else 'no'}",
        ]
        if use_membrane and membrane_params:
            if membrane_params.get("membrane_file"):
                lines.append(f"MEMBRANE_FILE {membrane_params['membrane_file']}")
        inp = td_p / "sp.inp"
        inp.write_text("\n".join(lines) + "\n")
        p = subprocess.run(
            [str(prime_bin), str(inp), "-NOJOBID", "-WAIT"],
            cwd=td_p,
            env=_schrodinger_env(schrod_root),
            capture_output=True,
            text=True,
        )
        out_m = td_p / "sp-out.maegz"
        if p.returncode == 0 and out_m.exists():
            ost = structure.StructureReader.read(str(out_m))
            val = ost.property.get("r_psp_Prime_Energy")
            if val is not None:
                return float(val)
    return None


def eval_prime_energy_exact_batch(
    refined_complexes: list[dict],
    opls_version: str = "OPLS4",
    use_membrane: bool = False,
    membrane_params: dict | None = None,
    n_workers: int | None = None,
) -> list[dict]:
    """Evaluate exact official Schrodinger r_psp_Prime_Energy (e.g. OPLS4) in parallel."""
    if not refined_complexes:
        return refined_complexes
    root = find_schrodinger_root()
    workers = min(len(refined_complexes), _default_workers(n_workers))

    def _task(item: dict) -> float | None:
        return _eval_single_prime_energy(
            item["complex_st"], opls_version, use_membrane, membrane_params, root
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        energies = list(ex.map(_task, refined_complexes))

    for item, pe in zip(refined_complexes, energies):
        if pe is not None:
            item["prime_energy_gpu"] = item.get("prime_energy")
            item["prime_energy"] = float(pe)
            item["complex_st"].property["r_psp_Prime_Energy"] = float(pe)
    return refined_complexes


def _eval_single_glide_redock(
    rec_st,
    lig_st,
    lig_coords: np.ndarray,
    inner_box: float,
    recep_vscale: float,
    recep_ccut: float,
    lig_vscale: float,
    lig_ccut: float,
    cv_cutoff: float,
    precision: str,
    opls_version: str,
    constraint_cfg: dict | None,
    schrod_root: str,
    stage3_mode: str = "mininplace",
) -> dict | None:
    glide_bin = Path(schrod_root) / "glide"
    if not glide_bin.exists():
        return None
    with tempfile.TemporaryDirectory(prefix="cuda_ifd_glide_") as td:
        td_p = Path(td)
        rec_mae = td_p / "rec.mae"
        lig_mae = td_p / "lig.mae"
        rec_st.write(str(rec_mae))
        lig_copy = lig_st.copy()
        lig_copy.setXYZ(lig_coords)
        lig_copy.write(str(lig_mae))

        center = lig_coords.mean(axis=0)
        span = float(np.linalg.norm(lig_coords.max(axis=0) - lig_coords.min(axis=0)))
        outer = max(20.0, min(36.0, inner_box + span + 6.0))
        ib = int(round(inner_box))
        ob = int(round(outer))

        grid_zip = td_p / "grid.zip"
        gg_lines = [
            f"GRIDFILE {grid_zip}",
            f"RECEP_FILE {rec_mae}",
            f"GRID_CENTER {center[0]:.3f},{center[1]:.3f},{center[2]:.3f}",
            f"INNERBOX {ib},{ib},{ib}",
            f"OUTERBOX {ob},{ob},{ob}",
            f"RECEP_CCUT {recep_ccut:.3f}",
            f"RECEP_VSCALE {recep_vscale:.3f}",
            f"FORCEFIELD {opls_version}",
        ]
        if constraint_cfg and constraint_cfg.get("constraint_file") and Path(constraint_cfg["constraint_file"]).exists():
            gg_lines.append(f"CONSTRAINT_FILE {constraint_cfg['constraint_file']}")
        gg_in = td_p / "gg.in"
        gg_in.write_text("\n".join(gg_lines) + "\n")

        env = _schrodinger_env(schrod_root)
        pg = subprocess.run(
            [str(glide_bin), str(gg_in), "-NOJOBID", "-WAIT"],
            cwd=td_p, env=env, capture_output=True, text=True,
        )
        if pg.returncode != 0 or not grid_zip.exists():
            return None

        mode = (stage3_mode or "mininplace").strip().lower()
        dock_method = "confgen" if mode == "redock" else "mininplace"
        eff_cv_cutoff = cv_cutoff if mode == "redock" else max(float(cv_cutoff), 100.0)
        dk_lines = [
            f"GRIDFILE {grid_zip}",
            f"LIGANDFILE {lig_mae}",
            f"DOCKING_METHOD {dock_method}",
            f"PRECISION {precision.upper()}",
            f"LIG_VSCALE {lig_vscale:.3f}",
            f"LIG_CCUT {lig_ccut:.3f}",
            f"CV_CUTOFF {eff_cv_cutoff:.3f}",
            f"FORCEFIELD {opls_version}",
            "POSES_PER_LIG 1",
        ]
        if constraint_cfg:
            if constraint_cfg.get("use_cons"):
                dk_lines.append(f"USE_CONS {constraint_cfg['use_cons']}")
            if constraint_cfg.get("nrequired_cons"):
                dk_lines.append(f"NREQUIRED_CONS {constraint_cfg['nrequired_cons']}")
            if constraint_cfg.get("core_restrain") and constraint_cfg.get("ref_ligand_file"):
                dk_lines.append("CORE_RESTRAIN yes")
                dk_lines.append(f"REF_LIGAND_FILE {constraint_cfg['ref_ligand_file']}")
                dk_lines.append(f"CORE_POS_MAX_RMSD {constraint_cfg.get('core_pos_max_rmsd', 1.0):.2f}")
                if constraint_cfg.get("core_definition"):
                    dk_lines.append(f"CORE_DEFINITION {constraint_cfg['core_definition']}")
                if constraint_cfg.get("core_smarts"):
                    dk_lines.append(f"CORE_SMARTS {constraint_cfg['core_smarts']}")

        dk_in = td_p / "dk.in"
        dk_in.write_text("\n".join(dk_lines) + "\n")
        pd = subprocess.run(
            [str(glide_bin), str(dk_in), "-NOJOBID", "-WAIT"],
            cwd=td_p, env=env, capture_output=True, text=True,
        )
        pv = td_p / "dk_pv.maegz"
        if pd.returncode != 0 or not pv.exists():
            return None
        pvs = list(structure.StructureReader(str(pv)))
        if len(pvs) < 2:
            return None
        pose = pvs[1]
        return {
            "coords": np.array(pose.getXYZ(), dtype=np.float64),
            "gscore": float(pose.property.get("r_i_glide_gscore", 0.0)),
            "docking_score": float(pose.property.get("r_i_docking_score", pose.property.get("r_i_glide_gscore", 0.0))),
            "evdw": float(pose.property.get("r_i_glide_evdw", 0.0)),
            "ecoul": float(pose.property.get("r_i_glide_ecoul", 0.0)),
            "hbond": float(pose.property.get("r_i_glide_hbond", 0.0)),
            "lipo": float(pose.property.get("r_i_glide_lipo", 0.0)),
            "emodel": float(pose.property.get("r_i_glide_emodel", 0.0)),
        }


def eval_glide_redock_exact_batch(
    refined_complexes: list[dict],
    lig_st,
    inner_box: float = 10.0,
    recep_vscale: float = 1.0,
    recep_ccut: float = 0.25,
    lig_vscale: float = 0.80,
    lig_ccut: float = 0.15,
    cv_cutoff: float = 0.0,
    precision: str = "SP",
    opls_version: str = "OPLS4",
    constraint_cfg: dict | None = None,
    n_workers: int | None = None,
    stage3_mode: str = "mininplace",
) -> list[dict | None]:
    """Evaluate exact official Schrodinger Glide OPLS4 mininplace scores in parallel."""
    if not refined_complexes:
        return []
    root = find_schrodinger_root()
    workers = min(len(refined_complexes), _default_workers(n_workers))

    def _task(rc_item: dict) -> dict | None:
        return _eval_single_glide_redock(
            rc_item["receptor_st"],
            lig_st,
            rc_item["ligand_coords"],
            inner_box,
            recep_vscale,
            recep_ccut,
            lig_vscale,
            lig_ccut,
            cv_cutoff,
            precision,
            opls_version,
            constraint_cfg,
            root,
            stage3_mode=stage3_mode,
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_task, refined_complexes))
