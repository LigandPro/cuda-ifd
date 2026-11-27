"""Covalent Induced Fit Docking (CovDock / Covalent IFD) support."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from cuda_ifd.stages.flex_trim import _parse_res_token

NUCLEOPHILE_ATOMS = {
    "CYS": "SG",
    "CYX": "SG",
    "CYM": "SG",
    "SER": "OG",
    "THR": "OG1",
    "LYS": "NZ",
    "TYR": "OH",
    "HIS": "NE2",
    "HID": "NE2",
    "HIE": "ND1",
    "ASP": "OD1",
    "GLU": "OE1",
}

COVALENT_BOND_LENGTHS = {
    (6, 16): 1.82,  # C-S
    (6, 8): 1.43,   # C-O
    (6, 7): 1.47,   # C-N
    (5, 8): 1.48,   # B-O
    (5, 16): 1.85,  # B-S
    (15, 8): 1.60,  # P-O
    (16, 16): 2.05, # S-S
}

# Common electrophilic warhead SMARTS (first atom = electrophilic center)
DEFAULT_WARHEAD_SMARTS = [
    "[CH2]=[CH]C(=O)N",    # acrylamide Michael acceptor
    "[CH2]=[CH]S(=O)(=O)", # vinyl sulfone
    "[CX2]#N",             # nitrile
    "[CX4]1[OX2][CX4]1",   # epoxide
    "[CH2]([Cl,Br,I])C(=O)N", # haloacetamide
    "[BX3](O)O",           # boronic acid
    "[CX3H1]=O",           # aldehyde
]


@dataclass
class CovalentSpec:
    enabled: bool = False
    residue_spec: str = ""
    receptor_atom_name: str | None = None
    ligand_atom_idx: int | None = None    # 0-based
    reaction_smarts: str | None = None
    bond_length: float | None = None
    tether_cutoff: float = 5.0


def parse_covalent_spec(params: dict[str, str], stage_kind: str = "") -> CovalentSpec:
    enabled = (
        stage_kind.upper() in ("COVALENT_DOCKING", "COVDOCK")
        or params.get("COVALENT", "no").strip().lower() in ("yes", "true", "1")
        or bool(params.get("COVALENT_RESIDUE"))
    )
    spec = CovalentSpec(enabled=enabled)
    if not enabled:
        return spec
    spec.residue_spec = params.get("COVALENT_RESIDUE", "").strip()
    spec.receptor_atom_name = params.get("COVALENT_RECEPTOR_ATOM", "").strip() or None
    if params.get("COVALENT_LIGAND_ATOM", "").strip().isdigit():
        spec.ligand_atom_idx = int(params["COVALENT_LIGAND_ATOM"].strip()) - 1
    spec.reaction_smarts = (
        params.get("REACTION_SMARTS")
        or params.get("COVALENT_SMARTS")
        or params.get("LIGAND_SMARTS")
    )
    if "COVALENT_BOND_LENGTH" in params:
        spec.bond_length = float(params["COVALENT_BOND_LENGTH"])
    if "COVALENT_CUTOFF" in params:
        spec.tether_cutoff = float(params["COVALENT_CUTOFF"])
    return spec


def find_receptor_nucleophile(rec_st, spec: CovalentSpec) -> tuple[int, np.ndarray, int]:
    """Return (1-based atom index, xyz, atomic_number) for the covalent receptor residue."""
    ch, rnum, insc = _parse_res_token(spec.residue_spec)
    res_atoms = [
        a for a in rec_st.atom
        if (not ch or a.chain.strip() == ch)
        and a.resnum == rnum
        and (not insc or (a.inscode or "").strip() == insc)
    ]
    if not res_atoms:
        raise ValueError(f"Covalent residue {spec.residue_spec!r} not found in receptor")

    resname = res_atoms[0].pdbres.strip().upper()
    target_name = (spec.receptor_atom_name or NUCLEOPHILE_ATOMS.get(resname, "")).upper()
    for a in res_atoms:
        if a.pdbname.strip().upper() == target_name:
            return a.index, np.array([a.x, a.y, a.z], dtype=np.float64), int(a.atomic_number)
    # Fallback to heaviest heteroatom in sidechain
    het = [a for a in res_atoms if a.atomic_number in (16, 8, 7) and a.pdbname.strip() not in ("N", "O")]
    if het:
        a = het[-1]
        return a.index, np.array([a.x, a.y, a.z], dtype=np.float64), int(a.atomic_number)
    raise ValueError(f"Nucleophilic atom {target_name!r} not found in {spec.residue_spec} ({resname})")


def find_ligand_electrophile(lig_st, spec: CovalentSpec) -> tuple[int, int]:
    """Return (0-based atom index, atomic_number) of the ligand covalent attachment atom."""
    if spec.ligand_atom_idx is not None and 0 <= spec.ligand_atom_idx < lig_st.atom_total:
        a = lig_st.atom[spec.ligand_atom_idx + 1]
        return spec.ligand_atom_idx, int(a.atomic_number)

    smarts_list = [spec.reaction_smarts] if spec.reaction_smarts else DEFAULT_WARHEAD_SMARTS
    try:
        from schrodinger.structutils import analyze
        for sm in smarts_list:
            if not sm:
                continue
            hits = analyze.evaluate_smarts(lig_st, sm)
            if hits and hits[0]:
                idx0 = hits[0][0] - 1
                return idx0, int(lig_st.atom[idx0 + 1].atomic_number)
    except Exception:
        pass

    # Fallback: first carbon bonded to heteroatom or double-bonded carbon
    for a in lig_st.atom:
        if a.atomic_number == 6:
            return a.index - 1, 6
    return 0, int(lig_st.atom[1].atomic_number)


def ideal_bond_length(z_lig: int, z_rec: int, spec: CovalentSpec) -> float:
    if spec.bond_length is not None:
        return spec.bond_length
    pair = (min(z_lig, z_rec), max(z_lig, z_rec))
    return COVALENT_BOND_LENGTHS.get(pair, COVALENT_BOND_LENGTHS.get((z_lig, z_rec), 1.80))


def tether_and_filter_covalent_poses(
    poses: list[dict],
    rec_st,
    lig_st,
    spec: CovalentSpec,
) -> tuple[list[dict], dict]:
    """Score poses by covalent tether proximity and snap reactive atom to ideal bond distance."""
    rec_idx1, rec_xyz, z_rec = find_receptor_nucleophile(rec_st, spec)
    lig_idx0, z_lig = find_ligand_electrophile(lig_st, spec)
    d0 = ideal_bond_length(z_lig, z_rec, spec)
    meta = {
        "rec_atom_idx1": rec_idx1,
        "lig_atom_idx0": lig_idx0,
        "bond_length": d0,
        "rec_xyz": rec_xyz,
    }

    if not poses:
        return poses, meta

    out = []
    for p in poses:
        xyz = np.array(p["coords"], dtype=np.float64)
        vec = xyz[lig_idx0] - rec_xyz
        dist = float(np.linalg.norm(vec))
        # Translate ligand smoothly along tether vector so reactive atom sits at ideal bond distance d0
        if dist > 1e-4:
            u = vec / dist
            shift = (d0 - dist) * u
        else:
            shift = np.array([d0, 0.0, 0.0])
        xyz_tethered = xyz + shift
        tether_pen = 0.5 * max(0.0, dist - spec.tether_cutoff) ** 2

        p_new = dict(p)
        p_new["coords"] = xyz_tethered
        p_new["pre_covalent_dist"] = dist
        p_new["covalent_meta"] = meta
        if isinstance(p_new.get("score"), dict):
            sc = dict(p_new["score"])
            sc["gscore_noncov"] = float(sc.get("gscore", 0.0))
            sc["gscore"] = float(sc.get("gscore", 0.0)) + tether_pen
            p_new["score"] = sc
        out.append(p_new)

    out.sort(key=lambda x: x["score"]["gscore"] if isinstance(x.get("score"), dict) else 0.0)
    return out, meta


def form_covalent_bond_in_complex(complex_st, n_rec_atoms: int, meta: dict):
    """Add the real covalent bond between receptor nucleophile and ligand electrophile in complex CT."""
    rec_idx1 = int(meta["rec_atom_idx1"])
    lig_idx1 = n_rec_atoms + int(meta["lig_atom_idx0"]) + 1
    out = complex_st.copy()
    if not out.areBound(rec_idx1, lig_idx1):
        # Remove one acidic thiol/hydroxyl hydrogen on receptor nucleophile if present (e.g. CYS HG / SER HG)
        rec_atom = out.atom[rec_idx1]
        h_to_del = [nbr.index for nbr in rec_atom.bonded_atoms if nbr.atomic_number == 1]
        if h_to_del:
            del_h = h_to_del[0]
            out.deleteAtoms([del_h])
            if del_h < rec_idx1:
                rec_idx1 -= 1
            if del_h < lig_idx1:
                lig_idx1 -= 1
        out.addBond(rec_idx1, lig_idx1, 1)
    out.property["s_cuda_ifd_covalent_bond"] = f"{rec_idx1}-{lig_idx1}"
    return out
