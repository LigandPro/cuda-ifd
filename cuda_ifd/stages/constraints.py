"""Glide-compatible docking constraints: Core RMSD (SMARTS/heavy), H-bond, positional, metal."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


@dataclass
class HBondConstraint:
    label: str
    atom_spec: str          # e.g. "A:83:O" or "A:83:HN"
    max_dist: float = 3.2
    required: bool = True


@dataclass
class PositionalConstraint:
    label: str
    xyz: np.ndarray
    radius: float = 2.0
    smarts: str | None = None
    required: bool = True


@dataclass
class ConstraintConfig:
    constraint_file: str | None = None
    use_cons: str | None = None
    nrequired_cons: int | None = None
    hbond_constraints: list[HBondConstraint] = field(default_factory=list)
    pos_constraints: list[PositionalConstraint] = field(default_factory=list)
    core_restrain: bool = False
    core_definition: str = "mcssmarts"
    core_smarts: str | None = None
    core_atoms: list[int] = field(default_factory=list)
    core_pos_max_rmsd: float = 1.0
    ref_ligand_file: str | None = None

    def is_active(self) -> bool:
        return bool(
            self.core_restrain
            or self.hbond_constraints
            or self.pos_constraints
            or self.constraint_file
        )

    def to_glide_dict(self) -> dict:
        return {
            "constraint_file": self.constraint_file,
            "use_cons": self.use_cons,
            "nrequired_cons": self.nrequired_cons,
            "core_restrain": self.core_restrain,
            "core_definition": self.core_definition,
            "core_smarts": self.core_smarts,
            "core_pos_max_rmsd": self.core_pos_max_rmsd,
            "ref_ligand_file": self.ref_ligand_file,
        }


def _parse_constraint_file(path: Path, cfg: ConstraintConfig) -> None:
    if not path.exists():
        return
    txt = path.read_text().strip()
    if not txt:
        return
    # JSON format support
    if txt.startswith("{") or txt.startswith("["):
        data = json.loads(txt)
        items = data if isinstance(data, list) else data.get("constraints", [])
        for idx, it in enumerate(items):
            kind = str(it.get("type", "")).lower()
            if kind in ("hbond", "h-bond", "metal"):
                cfg.hbond_constraints.append(
                    HBondConstraint(
                        label=str(it.get("label", f"hb_{idx + 1}")),
                        atom_spec=str(it["atom"]),
                        max_dist=float(it.get("max_dist", 3.2)),
                        required=bool(it.get("required", True)),
                    )
                )
            elif kind in ("positional", "pos", "sphere"):
                cfg.pos_constraints.append(
                    PositionalConstraint(
                        label=str(it.get("label", f"pos_{idx + 1}")),
                        xyz=np.array(it["xyz"], dtype=np.float64),
                        radius=float(it.get("radius", 2.0)),
                        smarts=it.get("smarts"),
                        required=bool(it.get("required", True)),
                    )
                )
        return

    # Schrodinger key-value / .con style format:
    #   HBOND <label> <chain:resnum:atomname> [max_dist]
    #   POSITIONAL <label> <x> <y> <z> <radius> [smarts]
    for raw in txt.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0].upper()
        if key in ("HBOND", "HBOND_CONSTRAINT", "METAL", "METAL_CONSTRAINT") and len(parts) >= 3:
            cfg.hbond_constraints.append(
                HBondConstraint(
                    label=parts[1],
                    atom_spec=parts[2],
                    max_dist=float(parts[3]) if len(parts) >= 4 else 3.2,
                )
            )
        elif key in ("POS", "POSITIONAL", "POS_CONSTRAINT") and len(parts) >= 6:
            cfg.pos_constraints.append(
                PositionalConstraint(
                    label=parts[1],
                    xyz=np.array([float(parts[2]), float(parts[3]), float(parts[4])], dtype=np.float64),
                    radius=float(parts[5]),
                    smarts=parts[6] if len(parts) >= 7 else None,
                )
            )


def parse_constraints_from_stage(params: dict[str, str], base_dir: Path) -> ConstraintConfig:
    cfg = ConstraintConfig()
    cfile = params.get("GRIDGEN_CONSTRAINT_FILE") or params.get("CONSTRAINT_FILE")
    if cfile:
        p = Path(cfile)
        if not p.is_absolute():
            p = base_dir / p
        cfg.constraint_file = str(p)
        _parse_constraint_file(p, cfg)

    cfg.use_cons = params.get("DOCKING_USE_CONS") or params.get("USE_CONS")
    nreq = params.get("DOCKING_NREQUIRED_CONS") or params.get("NREQUIRED_CONS")
    if nreq and nreq.strip().isdigit():
        cfg.nrequired_cons = int(nreq.strip())

    # Inline H-bond constraints: HBOND_CONSTRAINTS A:83:O,A:83:HN
    hb_inline = params.get("HBOND_CONSTRAINTS") or params.get("DOCKING_HBOND_CONSTRAINTS")
    if hb_inline:
        for idx, tok in enumerate(hb_inline.replace(";", ",").split(","), 1):
            t = tok.strip()
            if t:
                cfg.hbond_constraints.append(HBondConstraint(label=f"hb_{idx}", atom_spec=t))

    # Inline positional constraints: POS_CONSTRAINTS x,y,z,r[;...]
    pos_inline = params.get("POS_CONSTRAINTS") or params.get("DOCKING_POS_CONSTRAINTS")
    if pos_inline:
        for idx, tok in enumerate(pos_inline.split(";"), 1):
            vals = [x.strip() for x in tok.split(",") if x.strip()]
            if len(vals) >= 4:
                cfg.pos_constraints.append(
                    PositionalConstraint(
                        label=f"pos_{idx}",
                        xyz=np.array([float(vals[0]), float(vals[1]), float(vals[2])], dtype=np.float64),
                        radius=float(vals[3]),
                        smarts=vals[4] if len(vals) >= 5 else None,
                    )
                )

    core_flag = (params.get("DOCKING_CORE_RESTRAIN") or params.get("CORE_RESTRAIN") or "no").strip().lower()
    if core_flag in ("yes", "true", "1") or "DOCKING_CORE_SMARTS" in params or "CORE_SMARTS" in params:
        cfg.core_restrain = True
    cfg.core_definition = (params.get("DOCKING_CORE_DEFINITION") or params.get("CORE_DEFINITION") or "mcssmarts").strip().lower()
    cfg.core_smarts = params.get("DOCKING_CORE_SMARTS") or params.get("CORE_SMARTS")
    core_atoms_str = params.get("DOCKING_CORE_ATOMS") or params.get("CORE_ATOMS")
    if core_atoms_str:
        cfg.core_atoms = [int(x) - 1 for x in core_atoms_str.replace(",", " ").split() if x.strip().isdigit()]
    rmsd_s = params.get("DOCKING_CORE_POS_MAX_RMSD") or params.get("CORE_POS_MAX_RMSD") or params.get("CORE_FILTER")
    if rmsd_s:
        try:
            cfg.core_pos_max_rmsd = float(rmsd_s)
        except ValueError:
            pass
    ref_lig = params.get("DOCKING_REF_LIGAND_FILE") or params.get("REF_LIGAND_FILE")
    if ref_lig:
        rp = Path(ref_lig)
        cfg.ref_ligand_file = str(rp if rp.is_absolute() else (base_dir / rp))
    return cfg


def _find_receptor_atom_xyz(rec_st, atom_spec: str) -> tuple[np.ndarray, int] | None:
    """Resolve 'A:83:O' or ':83:O' or atom index to (xyz, atomic_number)."""
    spec = atom_spec.strip()
    if spec.isdigit():
        idx = int(spec)
        if 1 <= idx <= rec_st.atom_total:
            a = rec_st.atom[idx]
            return np.array([a.x, a.y, a.z], dtype=np.float64), int(a.atomic_number)
        return None
    parts = spec.split(":")
    if len(parts) == 3:
        ch, rnum_s, aname = parts[0].strip(), parts[1].strip(), parts[2].strip().upper()
        rnum = int("".join(c for c in rnum_s if c.isdigit() or c == "-"))
        for a in rec_st.atom:
            if (not ch or a.chain.strip() == ch) and a.resnum == rnum and a.pdbname.strip().upper() == aname:
                return np.array([a.x, a.y, a.z], dtype=np.float64), int(a.atomic_number)
    return None


def _compute_core_atom_pairs(lig_st, ref_st, cfg: ConstraintConfig) -> list[tuple[int, int]]:
    """Map (lig_idx0, ref_idx0) pairs for core RMSD evaluation."""
    if cfg.core_atoms:
        n_ref = ref_st.atom_total
        return [(i, i) for i in cfg.core_atoms if 0 <= i < lig_st.atom_total and i < n_ref]
    if cfg.core_smarts:
        try:
            from schrodinger.structutils import analyze
            lig_hits = analyze.evaluate_smarts(lig_st, cfg.core_smarts)
            ref_hits = analyze.evaluate_smarts(ref_st, cfg.core_smarts)
            if lig_hits and ref_hits and len(lig_hits[0]) == len(ref_hits[0]):
                return [(i - 1, j - 1) for i, j in zip(lig_hits[0], ref_hits[0])]
        except Exception:
            pass
    # Default: heavy-atom positional match (MCS via Schrodinger canvas/RDKit or same-order heavy atoms)
    try:
        from schrodinger.structutils import rmsd as sch_rmsd
        lig_h = [a.index - 1 for a in lig_st.atom if a.atomic_number > 1]
        ref_h = [a.index - 1 for a in ref_st.atom if a.atomic_number > 1]
        if len(lig_h) == len(ref_h) and lig_h:
            return list(zip(lig_h, ref_h))
    except Exception:
        pass
    lig_h = [a.index - 1 for a in lig_st.atom if a.atomic_number > 1]
    ref_h = [a.index - 1 for a in ref_st.atom if a.atomic_number > 1]
    k = min(len(lig_h), len(ref_h))
    return list(zip(lig_h[:k], ref_h[:k]))


def evaluate_and_filter_poses_with_constraints(
    poses: list[dict],
    rec_st,
    lig_st,
    cfg: ConstraintConfig,
    ref_lig_st=None,
) -> list[dict]:
    """Evaluate H-bond, positional, and core RMSD constraints; annotate and filter/rank poses."""
    if not poses or not cfg.is_active():
        return poses

    # Load reference ligand if core_restrain is active
    ref_st = ref_lig_st
    if cfg.core_restrain and ref_st is None and cfg.ref_ligand_file and Path(cfg.ref_ligand_file).exists():
        from schrodinger import structure
        ref_st = structure.StructureReader.read(cfg.ref_ligand_file)

    core_pairs = _compute_core_atom_pairs(lig_st, ref_st, cfg) if (cfg.core_restrain and ref_st is not None) else []
    ref_xyz = np.array(ref_st.getXYZ(), dtype=np.float64) if (core_pairs and ref_st is not None) else None

    # Pre-resolve ligand polar atoms (N, O, S, polar H) for H-bond checks
    lig_polar_idxs = []
    for a in lig_st.atom:
        if a.atomic_number in (7, 8, 16):
            lig_polar_idxs.append(a.index - 1)
        elif a.atomic_number == 1:
            if any(nbr.atomic_number in (7, 8, 16) for nbr in a.bonded_atoms):
                lig_polar_idxs.append(a.index - 1)
    if not lig_polar_idxs:
        lig_polar_idxs = [a.index - 1 for a in lig_st.atom if a.atomic_number > 1]

    # Pre-resolve receptor constraint atom coordinates
    resolved_hb = []
    for hc in cfg.hbond_constraints:
        hit = _find_receptor_atom_xyz(rec_st, hc.atom_spec)
        if hit is not None:
            resolved_hb.append((hc, hit[0]))

    # Pre-resolve positional SMARTS atom subsets
    resolved_pos = []
    for pc in cfg.pos_constraints:
        atom_idxs = None
        if pc.smarts:
            try:
                from schrodinger.structutils import analyze
                hits = analyze.evaluate_smarts(lig_st, pc.smarts)
                if hits:
                    atom_idxs = sorted({i - 1 for m in hits for i in m})
            except Exception:
                pass
        if not atom_idxs:
            atom_idxs = [a.index - 1 for a in lig_st.atom if a.atomic_number > 1]
        resolved_pos.append((pc, atom_idxs))

    total_cons = len(resolved_hb) + len(resolved_pos)
    n_req = cfg.nrequired_cons if cfg.nrequired_cons is not None else total_cons

    passing = []
    scored_all = []
    for pose in poses:
        xyz = np.asarray(pose["coords"], dtype=np.float64)
        met = 0
        penalty = 0.0

        for hc, r_xyz in resolved_hb:
            dmin = float(np.linalg.norm(xyz[lig_polar_idxs] - r_xyz[None, :], axis=-1).min())
            if dmin <= hc.max_dist:
                met += 1
            else:
                penalty += 2.5 * (dmin - hc.max_dist) ** 2

        for pc, aidxs in resolved_pos:
            dmin = float(np.linalg.norm(xyz[aidxs] - pc.xyz[None, :], axis=-1).min())
            if dmin <= pc.radius:
                met += 1
            else:
                penalty += 3.0 * (dmin - pc.radius) ** 2

        core_ok = True
        core_rmsd = 0.0
        if core_pairs and ref_xyz is not None:
            li = [p[0] for p in core_pairs]
            ri = [p[1] for p in core_pairs]
            diff = xyz[li] - ref_xyz[ri]
            core_rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))
            if core_rmsd > cfg.core_pos_max_rmsd:
                core_ok = False
                penalty += 5.0 * (core_rmsd - cfg.core_pos_max_rmsd) ** 2

        pose_out = dict(pose)
        pose_out["constraints_met"] = met
        pose_out["constraints_total"] = total_cons
        pose_out["core_rmsd"] = core_rmsd
        pose_out["constraint_penalty"] = penalty
        if "score" in pose_out and isinstance(pose_out["score"], dict):
            sc = dict(pose_out["score"])
            sc["gscore_raw"] = sc.get("gscore", 0.0)
            sc["gscore"] = float(sc.get("gscore", 0.0)) + penalty
            pose_out["score"] = sc

        ok = (met >= min(n_req, total_cons)) and core_ok
        if ok:
            passing.append(pose_out)
        scored_all.append(pose_out)

    # Return passing poses if any satisfy constraints; otherwise return best-scoring penalized poses
    selected = passing if passing else scored_all
    selected.sort(key=lambda p: p["score"]["gscore"] if isinstance(p.get("score"), dict) else 0.0)
    return selected
