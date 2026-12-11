"""STAGE TRIM_SIDECHAINS, VDW_SCALING, and PREDICT_FLEXIBILITY (1-to-1 with ifd_driver.py) on GPU."""
import numpy as np
from cuda_ifd.cuda_bridge import compute_sasa_gpu

VDW_RADII = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 15: 1.80, 16: 1.80, 17: 1.75, 35: 1.85, 53: 1.98}
SKIP_TRIM_RES = {"ALA", "GLY", "PRO", "CYS", "CYX", "HOH", "WAT"}
BB_ATOMS = {"N", "CA", "C", "O", "OXT", "H", "HN", "H1", "H2", "H3", "HA", "HA2", "HA3", "CB", "HB", "HB1", "HB2", "HB3"}


def _parse_res_token(token: str) -> tuple[str, int, str]:
    tok = token.strip()
    if ":" in tok:
        ch, rest = tok.split(":", 1)
    else:
        ch, rest = "", tok
    ch = ch.strip()
    rest = rest.strip()
    num_chars = []
    ins_chars = []
    for c in rest:
        if (c.isdigit() or (c == "-" and not num_chars)) and not ins_chars:
            num_chars.append(c)
        else:
            ins_chars.append(c)
    return ch, int("".join(num_chars)), "".join(ins_chars).strip()


def _match_residue_atoms(st, token: str) -> list[int]:
    ch, rnum, insc = _parse_res_token(token)
    idxs = [
        a.index - 1
        for a in st.atom
        if a.chain.strip() == ch and a.resnum == rnum and (not insc or (a.inscode or "").strip() == insc)
    ]
    if not idxs:
        idxs = [a.index - 1 for a in st.atom if a.resnum == rnum]
    return idxs


def parse_binding_site_coords(st, binding_site: str) -> tuple[np.ndarray, set[tuple[str, int]]]:
    """Parse 'ligand <chain>:<resnum>', bare '<chain>:<resnum>', 'residues ...', or 'xyz x,y,z'."""
    parts = binding_site.strip().split()
    coords = np.array(st.getXYZ(), dtype=np.float64)
    if not parts:
        return coords.mean(axis=0, keepdims=True), set()
    head = parts[0].lower()
    if head == "ligand" and len(parts) >= 2:
        idxs = _match_residue_atoms(st, parts[1])
        return coords[idxs], {(st.atom[i + 1].chain, st.atom[i + 1].resnum) for i in idxs}
    if head == "xyz":
        xyz = np.array([float(x) for x in " ".join(parts[1:]).replace(",", " ").split()[:3]], dtype=np.float64)
        return xyz[None, :], set()
    if head in ("residue", "residues"):
        res_specs = [x.strip() for x in " ".join(parts[1:]).replace(" ", ",").split(",") if x.strip()]
        idxs = []
        for rs in res_specs:
            idxs.extend(_match_residue_atoms(st, rs))
        return coords[idxs], set()
    if len(parts) == 1 and (":" in parts[0] or parts[0].lstrip("-").isdigit()):
        idxs = _match_residue_atoms(st, parts[0])
        return coords[idxs], {(st.atom[i + 1].chain, st.atom[i + 1].resnum) for i in idxs}
    res_specs = [x.strip() for x in " ".join(parts).replace(" ", ",").split(",") if x.strip()]
    idxs = []
    for rs in res_specs:
        idxs.extend(_match_residue_atoms(st, rs))
    return coords[idxs], set()


def get_apo_receptor(st, binding_site: str):
    """Remove co-crystallized ligand from receptor for docking / SASA."""
    apo = st.copy()
    _, lig_keys = parse_binding_site_coords(apo, binding_site)
    if lig_keys:
        del_idxs = [a.index for a in apo.atom if (a.chain, a.resnum) in lig_keys]
        if del_idxs:
            apo.deleteAtoms(del_idxs)
    return apo


def residue_label(res) -> str:
    ch = res.chain.strip()
    ins = (res.inscode or "").strip()
    return f"{ch}:{res.resnum}{ins}" if ch else f":{res.resnum}{ins}"


def mutate_residues_to_ala(st, res_labels: list[str]):
    """Trim sidechains beyond CB to Ala (keeping CB and adding/retaining geometry), matching TRIM_SIDECHAINS."""
    out = st.copy()
    if not res_labels:
        return out
    label_set = set(res_labels)
    del_atoms = []
    trimmed_res_keys: set[tuple[str, int, str]] = set()
    for res in out.residue:
        lbl = residue_label(res)
        if lbl in label_set and res.pdbres.strip() not in SKIP_TRIM_RES:
            for a in res.atom:
                if a.pdbname.strip() not in BB_ATOMS:
                    del_atoms.append(a.index)
            trimmed_res_keys.add((res.chain, res.resnum, res.inscode))
    if del_atoms:
        out.deleteAtoms(del_atoms)
    if trimmed_res_keys:
        cb_indices = []
        for res in out.residue:
            if (res.chain, res.resnum, res.inscode) in trimmed_res_keys:
                res.pdbres = "ALA "
                for a in res.atom:
                    if a.pdbname.strip() == "CB":
                        cb_indices.append(a.index)
        if cb_indices:
            try:
                from schrodinger.structutils import build as sch_build
                sch_build.add_hydrogens(out, atom_list=cb_indices)
            except Exception:
                pass
    return out


def run_trim_sidechains_stage(
    receptor_st,
    binding_site: str,
    residues_mode: str = "AUTO",
    distance_cutoff: float = 5.0,
    bfactor_cutoff: float = 40.0,
    residues_to_omit: str = "",
    max_residues: int | None = None,
):
    site_xyz, lig_keys = parse_binding_site_coords(receptor_st, binding_site)
    omit_set = {x.strip() for x in residues_to_omit.split(",") if x.strip()}

    qualified_scored: list[tuple[float, str]] = []
    if residues_mode.upper() == "AUTO":
        for res in receptor_st.residue:
            if (res.chain, res.resnum) in lig_keys:
                continue
            rname = res.pdbres.strip()
            if rname in SKIP_TRIM_RES:
                continue
            lbl = residue_label(res)
            if lbl in omit_set:
                continue
            sc_atoms = [a for a in res.atom if a.pdbname.strip() not in BB_ATOMS and a.atomic_number > 1]
            if not sc_atoms:
                continue
            sc_xyz = np.array([[a.x, a.y, a.z] for a in sc_atoms])
            dmin = float(np.linalg.norm(sc_xyz[:, None, :] - site_xyz[None, :, :], axis=-1).min())
            if dmin > distance_cutoff:
                continue
            avg_bfac = float(np.mean([float(a.temperature_factor or 0.0) for a in sc_atoms]))
            if avg_bfac >= bfactor_cutoff:
                qualified_scored.append((avg_bfac, lbl))
        qualified_scored.sort(key=lambda x: -x[0])
        if max_residues is not None and max_residues >= 0:
            qualified_scored = qualified_scored[:max_residues]
        qualified = [lbl for _, lbl in qualified_scored]
    else:
        qualified = []
        for tok in residues_mode.replace(",", " ").split():
            tok = tok.strip()
            if tok and tok not in omit_set:
                qualified.append(tok)
        if max_residues is not None and max_residues >= 0:
            qualified = qualified[:max_residues]

    trimmed = mutate_residues_to_ala(receptor_st, qualified)
    return trimmed, qualified


def run_vdw_scaling_stage(receptor_st, binding_site: str, sa_cutoff: float = 20.0, device_id: int = 3):
    """STAGE VDW_SCALING (Extended IFD): GPU SASA -> per-atom sidechain vdW scale factor."""
    apo = get_apo_receptor(receptor_st, binding_site)
    site_xyz, _ = parse_binding_site_coords(receptor_st, binding_site)
    coords = np.array(apo.getXYZ(), dtype=np.float64)
    radii = np.array([VDW_RADII.get(a.atomic_number, 1.70) for a in apo.atom], dtype=np.float64)
    sasa = compute_sasa_gpu(coords, radii, probe_radius=1.4, n_sphere_points=92, device_id=device_id)

    per_atom_scale = np.ones(apo.atom_total, dtype=np.float32)
    scaled_residues = []
    for res in apo.residue:
        rname = res.pdbres.strip()
        if rname in SKIP_TRIM_RES:
            continue
        sc_heavy = [a for a in res.atom if a.pdbname.strip() not in BB_ATOMS and a.atomic_number > 1]
        if not sc_heavy:
            continue
        sc_xyz = np.array([[a.x, a.y, a.z] for a in sc_heavy])
        dmin = float(np.linalg.norm(sc_xyz[:, None, :] - site_xyz[None, :, :], axis=-1).min())
        if dmin > 8.0:
            continue
        res_sasa = float(sum(sasa[a.index - 1] for a in sc_heavy))
        if res_sasa >= sa_cutoff:
            # Flexible exposed sidechain gets softer vdW radius (0.70) in Extended Variant B
            scale = 0.70 if res_sasa >= 40.0 else 0.80
            for a in res.atom:
                if a.pdbname.strip() not in BB_ATOMS:
                    per_atom_scale[a.index - 1] = scale
            scaled_residues.append((residue_label(res), res_sasa, scale))
    return per_atom_scale, scaled_residues


def run_predict_flexibility_stage(
    receptor_st,
    binding_site: str,
    short_cutoff: float = 5.0,
    long_cutoff: float = 6.0,
    salt_bridge_cutoff: float = 6.0,
    salt_bridge_distance: float = 4.0,
    salt_bridge_sasa: float = 0.10,
    max_atoms: int = 16,
    residues_to_omit: str = "",
    device_id: int = 3,
):
    """STAGE PREDICT_FLEXIBILITY (Extended IFD): GPU SASA + B-factor + salt-bridge Ala trimming."""
    apo = get_apo_receptor(receptor_st, binding_site)
    site_xyz, _ = parse_binding_site_coords(receptor_st, binding_site)
    omit_set = {x.strip() for x in residues_to_omit.split(",") if x.strip()}
    coords = np.array(apo.getXYZ(), dtype=np.float64)
    radii = np.array([VDW_RADII.get(a.atomic_number, 1.70) for a in apo.atom], dtype=np.float64)
    sasa = compute_sasa_gpu(coords, radii, probe_radius=1.4, n_sphere_points=92, device_id=device_id)

    # Identify salt bridges (charged N in ARG/LYS vs charged O in ASP/GLU within 4.0 A)
    pos_atoms = [a for a in apo.atom if a.pdbres.strip() in ("ARG", "LYS") and a.pdbname.strip() in ("NH1", "NH2", "NE", "NZ")]
    neg_atoms = [a for a in apo.atom if a.pdbres.strip() in ("ASP", "GLU") and a.pdbname.strip() in ("OD1", "OD2", "OE1", "OE2")]
    salt_bridged = set()
    for pa in pos_atoms:
        px = np.array([pa.x, pa.y, pa.z])
        for na in neg_atoms:
            if np.linalg.norm(px - np.array([na.x, na.y, na.z])) <= salt_bridge_distance:
                salt_bridged.add((pa.chain, pa.resnum))
                salt_bridged.add((na.chain, na.resnum))

    def select_for_cutoff(cutoff: float):
        candidates = []
        for res in apo.residue:
            rname = res.pdbres.strip()
            if rname in SKIP_TRIM_RES:
                continue
            lbl = residue_label(res)
            if lbl in omit_set:
                continue
            sc_heavy = [a for a in res.atom if a.pdbname.strip() not in BB_ATOMS and a.atomic_number > 1]
            if not sc_heavy:
                continue
            sc_xyz = np.array([[a.x, a.y, a.z] for a in sc_heavy])
            dmin = float(np.linalg.norm(sc_xyz[:, None, :] - site_xyz[None, :, :], axis=-1).min())
            if dmin > cutoff:
                continue
            res_sasa = float(sum(sasa[a.index - 1] for a in sc_heavy))
            rel_sasa = res_sasa / max(1.0, len(sc_heavy) * 45.0)
            avg_bfac = float(np.mean([float(a.temperature_factor or 0.0) for a in sc_heavy]))
            if (res.chain, res.resnum) in salt_bridged and rel_sasa < salt_bridge_sasa:
                continue
            if avg_bfac >= 40.0 or rel_sasa >= 0.45:
                candidates.append((avg_bfac + 50.0 * rel_sasa, len(sc_heavy), lbl))
        candidates.sort(reverse=True)
        chosen = []
        atom_budget = 0
        for _, n_sc, lbl in candidates:
            if atom_budget + n_sc <= max_atoms:
                chosen.append(lbl)
                atom_budget += n_sc
        return chosen

    short_res = select_for_cutoff(short_cutoff)
    long_res = select_for_cutoff(long_cutoff)
    apo_short = mutate_residues_to_ala(apo, short_res)
    apo_long = mutate_residues_to_ala(apo, long_res)
    return apo, apo_short, apo_long, short_res, long_res
