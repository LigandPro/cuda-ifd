"""Implicit membrane slab model (USE_MEMBRANE yes) for CUDA-IFD Prime refinement."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class MembraneSpec:
    enabled: bool = False
    z_min: float = -15.0
    z_max: float = 15.0
    transition_width: float = 3.0
    eps_membrane: float = 2.0
    membrane_file: str | None = None

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "z_min": self.z_min,
            "z_max": self.z_max,
            "transition_width": self.transition_width,
            "eps_membrane": self.eps_membrane,
            "membrane_file": self.membrane_file,
        }


def detect_membrane_spec(
    st,
    params: dict[str, str],
    base_dir: Path | None = None,
) -> MembraneSpec:
    """Detect implicit membrane slab boundaries from .inp params, Maestro properties, or receptor TM core."""
    use_mem = params.get("USE_MEMBRANE", "no").strip().lower() in ("yes", "true", "1")
    spec = MembraneSpec(enabled=use_mem)
    if not use_mem:
        return spec

    if "MEMBRANE_FILE" in params and params["MEMBRANE_FILE"].strip():
        mf = Path(params["MEMBRANE_FILE"].strip())
        if not mf.is_absolute() and base_dir is not None:
            mf = base_dir / mf
        spec.membrane_file = str(mf)

    # 1. Explicit Maestro properties (Schrodinger Prime membrane setup writes r_psp_Membrane_z_min / z_max)
    zmin_prop = st.property.get("r_psp_Membrane_z_min") if hasattr(st, "property") else None
    zmax_prop = st.property.get("r_psp_Membrane_z_max") if hasattr(st, "property") else None
    if zmin_prop is not None and zmax_prop is not None:
        spec.z_min = float(zmin_prop)
        spec.z_max = float(zmax_prop)
        return spec

    # 2. Explicit .inp parameters
    thickness = float(params.get("MEMBRANE_THICKNESS", "30.0"))
    if "MEMBRANE_CENTER_Z" in params:
        cz = float(params["MEMBRANE_CENTER_Z"])
        spec.z_min = cz - 0.5 * thickness
        spec.z_max = cz + 0.5 * thickness
        return spec

    # 3. Fallback: infer transmembrane hydrophobic core Z-center from hydrophobic CA atoms
    hydrophobic_res = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO"}
    zs = [
        float(a.z)
        for a in st.atom
        if a.pdbname.strip() == "CA" and a.pdbres.strip() in hydrophobic_res
    ]
    cz = float(np.median(zs)) if zs else float(np.mean(np.array(st.getXYZ())[:, 2]))
    spec.z_min = cz - 0.5 * thickness
    spec.z_max = cz + 0.5 * thickness
    return spec


def compute_membrane_slab_fraction(coords: np.ndarray, spec: MembraneSpec) -> np.ndarray:
    """Return smooth membrane slab weight s(z) in [0, 1] per atom (1 = membrane core, 0 = bulk water)."""
    n = coords.shape[0]
    if not spec.enabled:
        return np.zeros(n, dtype=np.float64)
    z = coords[:, 2]
    w = max(spec.transition_width, 0.5)
    # Smooth logistic product across [z_min, z_max]
    left = 0.5 * (1.0 + np.tanh((z - spec.z_min) / (0.5 * w)))
    right = 0.5 * (1.0 + np.tanh((spec.z_max - z) / (0.5 * w)))
    return np.clip(left * right, 0.0, 1.0)


def apply_membrane_to_dielectrics(
    coords: np.ndarray,
    vd_eps: np.ndarray,
    gb_scales: np.ndarray,
    spec: MembraneSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Modulate per-atom dielectric and GB descreening scale for Prime-style implicit membrane."""
    if not spec.enabled:
        return vd_eps, gb_scales
    frac = compute_membrane_slab_fraction(coords, spec)
    # Inside hydrophobic slab (eps_mem ~ 2.0 vs water 80.0):
    # - boost effective internal dielectric toward eps_mem for Coulomb damping consistency
    # - strongly reduce polar GB water-solvation contribution inside membrane core
    new_eps = vd_eps * (1.0 - frac) + np.maximum(vd_eps, spec.eps_membrane) * frac
    new_gb_scale = gb_scales * (1.0 - 0.85 * frac)
    return new_eps, new_gb_scale
