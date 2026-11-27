"""Extract exact OPLS parameters (via Schrodinger mmffld) + VSGB 2.1 variable dielectric."""
import math
import os
from pathlib import Path
import numpy as np

from cuda_ifd.cuda_bridge import (
    BendTerm,
    CudaForceField,
    ImproperTerm,
    NonbondAtom,
    Pair14Term,
    StretchTerm,
    TorsionTerm,
)

# Standard Bondi/OBC2 intrinsic radii (A) and HCT descreening scales
OBC_RADII = {
    1: (1.20, 0.85),   # H (1.30 if polar N/O)
    6: (1.70, 0.72),   # C
    7: (1.55, 0.79),   # N
    8: (1.50, 0.85),   # O
    9: (1.50, 0.88),   # F
    15: (1.85, 0.86),  # P
    16: (1.80, 0.96),  # S
    17: (1.70, 0.80),  # Cl
    35: (1.85, 0.80),  # Br
    53: (1.98, 0.80),  # I
}


_OPLS_FALLBACK_WARNED = False


def find_schrodinger_root(schrodinger_root: str | None = None) -> str:
    if schrodinger_root and Path(schrodinger_root).exists():
        return schrodinger_root
    for cand in (
        os.environ.get("SCHRODINGER"),
        "/mnt/ligandpro/soft/drug_design/schrodinger-2026-2",
        "/mnt/ligandpro/soft/drug_design/schrodinger",
    ):
        if cand and Path(cand).exists():
            return cand
    return "/mnt/ligandpro/soft/drug_design/schrodinger"


def resolve_opls_version(opls_version: str | None, strict: bool = False) -> str:
    global _OPLS_FALLBACK_WARNED
    if not opls_version:
        return "OPLS_2005"
    norm = opls_version.strip().upper().replace("-", "_")
    if norm in ("OPLS_2005", "OPLS2005", "F14", "14"):
        return "OPLS_2005"
    if strict:
        raise ValueError(
            f"mmffld redacts parameter constants for {opls_version}; use OPLS_2005 (F14) "
            "or omit --strict-opls to fall back automatically."
        )
    if not _OPLS_FALLBACK_WARNED:
        import sys
        print(
            f"[cuda-ifd] Note: requested {opls_version}, but Schrodinger mmffld redacts F16 constants "
            "without a developer license; falling back to OPLS_2005 (F14).",
            file=sys.stderr,
        )
        _OPLS_FALLBACK_WARNED = True
    return "OPLS_2005"


def load_agbnp2_vd_rules(schrodinger_root: str | None = None):
    root = find_schrodinger_root(schrodinger_root)
    matches = list(Path(root).glob("mmshare-v*/data/agbnp/agbnp2_vd.param"))
    if not matches:
        return []
    rules = []
    for line in matches[0].read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                eps_val = float(parts[0])
                smarts = parts[1]
                rules.append((eps_val, smarts))
            except ValueError:
                pass
    return rules


def assign_vsgb_dielectrics(st, schrodinger_root: str | None = None) -> np.ndarray:
    """Assign Schrodinger VSGB 2.1 variable internal dielectric per atom (agbnp2_vd.param + protein charged groups)."""
    n = st.atom_total
    eps = np.ones(n, dtype=np.float64)
    assigned = np.zeros(n, dtype=bool)
    for a in st.atom:
        idx = a.index - 1
        res = a.pdbres.strip()
        aname = a.pdbname.strip()
        if res == "ARG" and aname in ("NE", "HE", "CZ", "NH1", "HH11", "HH12", "NH2", "HH21", "HH22"):
            eps[idx] = 2.11; assigned[idx] = True
        elif res == "ASP" and aname in ("CG", "OD1", "OD2"):
            eps[idx] = 2.78; assigned[idx] = True
        elif res == "GLU" and aname in ("CD", "OE1", "OE2"):
            eps[idx] = 2.78; assigned[idx] = True
        elif res == "LYS" and aname in ("CE", "NZ", "HZ1", "HZ2", "HZ3"):
            eps[idx] = 2.00; assigned[idx] = True
        elif res == "HIP" and aname in ("CG", "ND1", "HD1", "CD2", "CE1", "NE2", "HE2"):
            eps[idx] = 2.00; assigned[idx] = True
    try:
        from schrodinger.structutils import analyze
        for val, smarts in load_agbnp2_vd_rules(schrodinger_root):
            try:
                hits = analyze.evaluate_smarts(st, smarts)
            except Exception:
                continue
            for match in hits:
                if match:
                    aidx = match[0] - 1
                    if 0 <= aidx < n and not assigned[aidx]:
                        eps[aidx] = val
                        assigned[aidx] = True
    except Exception:
        pass
    return eps


def _read_all_mmffld(fn, handle):
    items = []
    idx = 0
    # Redirect C stderr fd(2) to /dev/null during loop-termination probe so mmffld out-of-range check is silent
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 2)
        while True:
            try:
                items.append(fn(handle, idx))
                idx += 1
            except Exception:
                break
    finally:
        os.dup2(saved_fd, 2)
        os.close(saved_fd)
        os.close(devnull_fd)
    return items


def extract_opls_from_structure(
    st,
    opls_version: str = "OPLS_2005",
    vdw_scales: np.ndarray | None = None,
    mobile_mask: np.ndarray | None = None,
    assign_vsgb: bool = True,
    membrane_spec=None,
):
    """Extract exact OPLS force field from Schrodinger mmffld into CudaForceField.

    Also returns (mmffld_ref_energy, mmffld_ref_forces) for immediate validation.
    """
    from schrodinger.infra import mm
    from schrodinger.forcefield import OPLSVersion

    resolved = resolve_opls_version(opls_version, strict=False)
    ver = OPLSVersion.F14 if resolved == "OPLS_2005" else OPLSVersion.F16

    mm.mmffld_initialize(mm.MMERR_DEFAULT_HANDLER)
    h = mm.mmffld_new(ver)
    try:
        mm.mmffld_setOption(h, mm.MMFfldOption_SYS_CUTOFF, 0, 999.0, '')
        mm.mmffld_enterMol(h, st)
        e_ref, f_ref = mm.mmffld_getEnergyForce(h)
        e_ref = list(e_ref)
        f_ref = np.array(f_ref, dtype=np.float64).reshape(st.atom_total, 3)

        # Suppress noisy FATAL stderr on out-of-range loop termination by binary-searching count cleanly?
        # Even better: use mmffld_getParameterTotal? We'll redirect C stderr briefly or use known counts.
        stretches = _read_all_mmffld(mm.mmffld_getStretch_reveal_ok, h)
        bends = _read_all_mmffld(mm.mmffld_getBending_reveal_ok, h)
        torsions = _read_all_mmffld(mm.mmffld_getTorsion_reveal_ok, h)
        impropers = _read_all_mmffld(mm.mmffld_getImpTorsion_reveal_ok, h)
        nb14 = _read_all_mmffld(mm.mmffld_getNB14Pairs, h)

        n = st.atom_total
        nb_raw = [mm.mmffld_getNonbond_reveal_ok(h, i + 1) for i in range(n)]
        excl_lists = [sorted(mm.mmffld_getExcludedAtoms(h, i)) for i in range(n)]
    finally:
        mm.mmffld_delete(h)
        mm.mmffld_terminate()

    vd_eps = assign_vsgb_dielectrics(st) if assign_vsgb else np.ones(n, dtype=np.float64)
    coords_np = np.array(st.getXYZ(), dtype=np.float64)
    gb_radii_arr = np.empty(n, dtype=np.float64)
    gb_scales_arr = np.empty(n, dtype=np.float64)
    for i in range(n):
        atom = st.atom[i + 1]
        anum = atom.atomic_number
        gb_r, gb_s = OBC_RADII.get(anum, (1.70, 0.80))
        if anum == 1:
            for nbr in atom.bonded_atoms:
                if nbr.atomic_number in (7, 8, 16):
                    gb_r = 1.30
                    break
        gb_radii_arr[i] = gb_r
        gb_scales_arr[i] = gb_s
    if membrane_spec is not None and getattr(membrane_spec, "enabled", False):
        from cuda_ifd.stages.membrane import apply_membrane_to_dielectrics
        vd_eps, gb_scales_arr = apply_membrane_to_dielectrics(coords_np, vd_eps, gb_scales_arr, membrane_spec)

    atoms_arr = (NonbondAtom * n)()
    for i in range(n):
        sig, eps, q = nb_raw[i]
        vs = float(vdw_scales[i]) if vdw_scales is not None else 1.0
        mob = int(mobile_mask[i]) if mobile_mask is not None else 1
        atoms_arr[i] = NonbondAtom(
            sigma=float(sig),
            epsilon=float(eps),
            charge=float(q),
            vdw_scale=vs,
            gb_radius=float(gb_radii_arr[i]),
            gb_scale=float(gb_scales_arr[i]),
            vd_eps_in=float(vd_eps[i]),
            is_mobile=mob,
        )

    s_arr = (StretchTerm * len(stretches))()
    for idx, (i, j, k, r0, *_) in enumerate(stretches):
        s_arr[idx] = StretchTerm(i=int(i), j=int(j), k=float(k), r0=float(r0))

    b_arr = (BendTerm * len(bends))()
    for idx, (i, j, k, kth, th0_deg, *_) in enumerate(bends):
        b_arr[idx] = BendTerm(i=int(i), j=int(j), k=int(k), k_theta=float(kth), theta0=math.radians(float(th0_deg)))

    t_arr = (TorsionTerm * len(torsions))()
    for idx, (i, j, k, l, vs, *_) in enumerate(torsions):
        t_arr[idx] = TorsionTerm(
            i=int(i), j=int(j), k=int(k), l=int(l),
            v1=float(vs[0]), v2=float(vs[1]), v3=float(vs[2]), v4=float(vs[3]),
        )

    imp_arr = (ImproperTerm * len(impropers))()
    for idx, (i, j, k, l, v2, *_) in enumerate(impropers):
        imp_arr[idx] = ImproperTerm(i=int(i), j=int(j), k=int(k), l=int(l), v2=float(v2))

    p14_arr = (Pair14Term * len(nb14))()
    for idx, (i, j) in enumerate(nb14):
        p14_arr[idx] = Pair14Term(i=int(i), j=int(j))

    # Build CSR exclusion arrays (sorted per atom)
    offsets = np.zeros(n + 1, dtype=np.int32)
    flat_excl = []
    for i in range(n):
        offsets[i] = len(flat_excl)
        flat_excl.extend(excl_lists[i])
    offsets[n] = len(flat_excl)
    excl_atoms = np.array(flat_excl, dtype=np.int32)

    cff = CudaForceField(s_arr if False else atoms_arr, s_arr, b_arr, t_arr, imp_arr, p14_arr, offsets, excl_atoms)
    return cff, e_ref, f_ref
