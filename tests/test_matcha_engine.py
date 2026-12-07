"""Unit tests for Matcha pose-generation engine, topology transfer, filtering, and hybrid merging."""
import tempfile
from pathlib import Path
import numpy as np

from cuda_ifd.cli import parse_schrodinger_args, build_matcha_config
from cuda_ifd.inp_parser import parse_ifd_inp
from cuda_ifd.stages.matcha_engine import (
    MatchaConfig,
    filter_and_rank_matcha_poses,
    merge_hybrid_pose_pools,
    parse_matcha_config_from_spec,
    resolve_matcha_runtime,
    transfer_heavy_coords_to_maestro,
)


class _MockAtom:
    def __init__(self, idx: int, z: int, xyz: tuple[float, float, float]):
        self.index = idx
        self.atomic_number = z
        self.x, self.y, self.z = xyz
        self.bonded_atoms: list[_MockAtom] = []


class _MockStructure:
    def __init__(self, atoms: list[_MockAtom]):
        self.atom = atoms
        self.atom_total = len(atoms)

    def getXYZ(self) -> np.ndarray:
        return np.array([[a.x, a.y, a.z] for a in self.atom], dtype=np.float64)


def _make_ethanol_structure() -> _MockStructure:
    atoms = [
        _MockAtom(1, 6, (0.0, 0.0, 0.0)),
        _MockAtom(2, 6, (1.52, 0.0, 0.0)),
        _MockAtom(3, 8, (2.02, 1.33, 0.0)),
        _MockAtom(4, 1, (-0.36, 1.03, 0.0)),
        _MockAtom(5, 1, (-0.36, -0.51, 0.89)),
        _MockAtom(6, 1, (-0.36, -0.51, -0.89)),
        _MockAtom(7, 1, (1.88, -0.51, 0.89)),
        _MockAtom(8, 1, (1.88, -0.51, -0.89)),
        _MockAtom(9, 1, (2.98, 1.33, 0.0)),
    ]
    bonds = [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5), (1, 6), (1, 7), (2, 8)]
    for i, j in bonds:
        atoms[i].bonded_atoms.append(atoms[j])
        atoms[j].bonded_atoms.append(atoms[i])
    return _MockStructure(atoms)


def test_cli_and_inp_matcha_config():
    args = parse_schrodinger_args([
        "--hybrid",
        "--matcha-samples", "32",
        "--matcha-clash-policy", "strict",
        "--matcha-blind",
        "--hybrid-rmsd-dedup", "0.9",
        "--hybrid-matcha-fraction", "0.6",
        "job.inp",
    ])
    assert args.dock_engine == "hybrid"
    assert args.matcha_samples == 32
    assert args.matcha_clash_policy == "strict"
    assert args.matcha_blind is True
    assert abs(args.hybrid_rmsd_dedup - 0.9) < 1e-9
    assert abs(args.hybrid_matcha_fraction - 0.6) < 1e-9

    inp_text = """INPUT_FILE /tmp/rec.mae
DOCKING_ENGINE matcha
MATCHA_SAMPLES 40
MATCHA_CLASH_POLICY relaxed

STAGE GLIDE_DOCKING2
  LIGAND_FILE /tmp/lig.mae
  DOCKING_POSES_PER_LIG 20
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "job.inp"
        p.write_text(inp_text)
        spec = parse_ifd_inp(str(p))

    args_plain = parse_schrodinger_args([str(p)])
    cfg = parse_matcha_config_from_spec(spec, build_matcha_config(args_plain))
    assert cfg.engine == "matcha"
    assert cfg.n_samples == 40
    assert cfg.clash_policy == "relaxed"

    args_grid = parse_schrodinger_args(["--dock-engine", "grid", str(p)])
    cfg_grid = parse_matcha_config_from_spec(spec, build_matcha_config(args_grid))
    assert cfg_grid.engine == "grid"


def test_coordinate_transfer_rigid_and_scrambled_isomorphism():
    st = _make_ethanol_structure()
    orig = st.getXYZ()
    heavy_orig = orig[:3]

    theta = np.deg2rad(73.0)
    phi = np.deg2rad(-41.0)
    Rz = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(phi), -np.sin(phi)], [0.0, np.sin(phi), np.cos(phi)]])
    R = Rz @ Rx
    t = np.array([12.5, -4.3, 8.7])
    expected_full = (orig @ R.T) + t

    transferred = transfer_heavy_coords_to_maestro(
        st,
        (heavy_orig @ R.T) + t,
        heavy_elements=[6, 6, 8],
        heavy_bonds=[[0, 1, 1.0], [1, 2, 1.0]],
    )
    assert np.allclose(transferred, expected_full, atol=1e-6)

    perm = [2, 0, 1]
    scrambled_coords = ((heavy_orig @ R.T) + t)[perm]
    scrambled_elems = [8, 6, 6]
    scrambled_bonds = [[1, 2, 1.0], [2, 0, 1.0]]
    transferred_iso = transfer_heavy_coords_to_maestro(
        st, scrambled_coords, scrambled_elems, scrambled_bonds
    )
    assert np.allclose(transferred_iso, expected_full, atol=1e-6)

    for h_idx, parent_idx in [(3, 0), (4, 0), (5, 0), (6, 1), (7, 1), (8, 2)]:
        d_orig = np.linalg.norm(orig[h_idx] - orig[parent_idx])
        d_new = np.linalg.norm(transferred_iso[h_idx] - transferred_iso[parent_idx])
        assert abs(d_orig - d_new) < 1e-6


def test_ifd_clash_policy_and_dedup():
    st = _make_ethanol_structure()
    base_heavy = st.getXYZ()[:3]
    elems = [6, 6, 8]
    bonds = [[0, 1, 1.0], [1, 2, 1.0]]

    coords = np.stack([
        base_heavy,
        base_heavy + np.array([0.1, 0.0, 0.0]),
        base_heavy + np.array([0.0, 5.0, 0.0]),
        base_heavy + np.array([3.0, 0.0, 0.0]),
    ], axis=0)
    meta = [
        {"error_estimate_0": 0.5, "pb_passed_count": 2, "not_far": True, "no_int_clash": True, "no_clash": False, "no_vol_clash": False, "buried_frac": 0.8, "intramol_valid": True},
        {"error_estimate_0": 0.6, "pb_passed_count": 2, "not_far": True, "no_int_clash": True, "no_clash": False, "no_vol_clash": False, "buried_frac": 0.8, "intramol_valid": True},
        {"error_estimate_0": 0.2, "pb_passed_count": 3, "not_far": True, "no_int_clash": False, "no_clash": True, "no_vol_clash": True, "buried_frac": 0.9, "intramol_valid": True},
        {"error_estimate_0": 1.1, "pb_passed_count": 4, "not_far": True, "no_int_clash": True, "no_clash": True, "no_vol_clash": True, "buried_frac": 0.7, "intramol_valid": True},
    ]

    relaxed, stats_r = filter_and_rank_matcha_poses(
        st, meta, coords, elems, bonds, clash_policy="relaxed", max_poses=10, rmsd_dedup=0.5
    )
    assert len(relaxed) == 2
    assert relaxed[0]["score"]["matcha_error"] == 0.5  # side-chain clash kept & ranked first
    assert relaxed[1]["score"]["matcha_error"] == 1.1
    assert relaxed[0]["score"]["pose_source"] == "matcha"
    assert stats_r["n_pb4"] == 1

    strict, _ = filter_and_rank_matcha_poses(
        st, meta, coords, elems, bonds, clash_policy="strict", max_poses=10, rmsd_dedup=0.5
    )
    assert len(strict) == 1
    assert strict[0]["score"]["matcha_error"] == 1.1


def test_hybrid_pool_merge_and_dedup():
    st = _make_ethanol_structure()
    base = st.getXYZ()

    matcha_poses = [
        {"coords": base + np.array([0.0, 0.0, 0.0]), "score": {"gscore": -9.5, "matcha_error": 0.5, "pose_source": "matcha"}},
        {"coords": base + np.array([4.0, 0.0, 0.0]), "score": {"gscore": -8.8, "matcha_error": 1.2, "pose_source": "matcha"}},
        {"coords": base + np.array([8.0, 0.0, 0.0]), "score": {"gscore": -8.0, "matcha_error": 2.0, "pose_source": "matcha"}},
    ]
    grid_poses = [
        {"coords": base + np.array([0.2, 0.0, 0.0]), "score": {"gscore": -10.2, "pose_source": "grid"}},
        {"coords": base + np.array([0.0, 4.0, 0.0]), "score": {"gscore": -9.8, "pose_source": "grid"}},
        {"coords": base + np.array([0.0, 8.0, 0.0]), "score": {"gscore": -9.1, "pose_source": "grid"}},
    ]

    merged, hstats = merge_hybrid_pose_pools(
        matcha_poses, grid_poses, st, max_poses=4, rmsd_dedup=0.75, matcha_fraction=0.5
    )
    assert hstats["total"] == 4
    assert hstats["matcha_kept"] == 2
    assert hstats["grid_kept"] == 2
    sources = [p["score"]["pose_source"] for p in merged]
    assert sources.count("matcha") == 2 and sources.count("grid") == 2


def test_runtime_autodiscovery():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "venv" / "bin").mkdir(parents=True)
        py = root / "venv" / "bin" / "python"
        py.write_text("#!/bin/sh\n")
        (root / "checkpoints" / "pipeline" / "stage1").mkdir(parents=True)
        (root / "src" / "matcha").mkdir(parents=True)
        (root / "src" / "matcha" / "cli.py").write_text("# mock\n")
        (root / "hf" / "hub" / "models--facebook--esm2_t12_35M_UR50D").mkdir(parents=True)

        rt = resolve_matcha_runtime(MatchaConfig(engine="matcha", matcha_dir=str(root)))
        assert rt.python_bin == py
        assert rt.checkpoints_dir == root / "checkpoints"
        assert rt.matcha_repo == root / "src"
        assert rt.hf_home == root / "hf"


if __name__ == "__main__":
    test_cli_and_inp_matcha_config()
    test_coordinate_transfer_rigid_and_scrambled_isomorphism()
    test_ifd_clash_policy_and_dedup()
    test_hybrid_pool_merge_and_dedup()
    test_runtime_autodiscovery()
    print("ALL MATCHA ENGINE UNIT TESTS PASSED")

