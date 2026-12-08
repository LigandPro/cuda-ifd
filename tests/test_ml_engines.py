"""Unit tests for Stage-1 ML engines, V2000 SDF loader, CLI flags, and SORT_AND_FILTER retention."""
from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np

from cuda_ifd.cli import build_matcha_config, parse_schrodinger_args
from cuda_ifd.stages.matcha_engine import MatchaConfig
from cuda_ifd.stages.ml_engines import (
    parse_v2000_sdf_heavy,
    resolve_external_sdf_for_inp,
)
from cuda_ifd.stages.pipeline import filter_refined_complexes


SAMPLE_AROMATIC_V2000_SDF = """pose_0
  OpenMM

  4  3  0  0  0  0  0  0  0  0999 V2000
    1.0000    2.0000    3.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.4000    2.0000    3.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
    3.1000    3.2000    3.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.5000    1.1000    3.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  4  0  0  0  0
  2  3  1  0  0  0  0
  1  4  1  0  0  0  0
M  END
> <CNNscore>
0.91

> <minimizedAffinity>
-9.4

$$$$
pose_1
  OpenMM

  4  3  0  0  0  0  0  0  0  0999 V2000
    5.0000    6.0000    7.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    6.4000    6.0000    7.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
    7.1000    7.2000    7.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    4.5000    5.1000    7.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  4  0  0  0  0
  2  3  1  0  0  0  0
  1  4  1  0  0  0  0
M  END
$$$$
"""


def test_cli_new_ml_engines_and_stage3_mode():
    a1 = parse_schrodinger_args(["--balmus", "--stage3-mode", "redock", "job.inp"])
    assert a1.dock_engine == "balmus"
    assert a1.stage3_mode == "redock"
    cfg1 = build_matcha_config(a1)
    assert cfg1.normalized_engine() == "balmus"
    assert cfg1.stage3_mode == "redock"

    a2 = parse_schrodinger_args(["--sigmatcha484k", "--engine-checkpoint", "/tmp/ckpt", "job.inp"])
    assert a2.dock_engine == "sigmatcha484k"
    assert a2.engine_checkpoint == "/tmp/ckpt"

    a3 = parse_schrodinger_args(["--external-poses", "/tmp/poses.sdf", "job.inp"])
    assert a3.dock_engine == "external"
    assert a3.external_poses == "/tmp/poses.sdf"
    assert MatchaConfig(external_poses="/tmp/poses.sdf").normalized_engine() == "external"

    for flag, expected in (
        ("--matcha564k", "matcha564k"),
        ("--sigmatcha", "sigmatcha"),
    ):
        parsed = parse_schrodinger_args([flag, "job.inp"])
        assert parsed.dock_engine == expected


def test_v2000_sdf_parser_handles_aromatic_bonds_and_props():
    with tempfile.TemporaryDirectory() as td:
        sdf = Path(td) / "poses.sdf"
        sdf.write_text(SAMPLE_AROMATIC_V2000_SDF)
        meta, coords, elems, bonds = parse_v2000_sdf_heavy(sdf)
    assert coords.shape == (2, 3, 3)
    assert elems == [6, 7, 8]
    assert bonds == [[0, 1], [1, 2]]
    assert abs(meta[0]["cnn_score"] - 0.91) < 1e-9
    assert abs(meta[0]["minimized_affinity"] - (-9.4)) < 1e-9
    assert np.allclose(coords[1, 0], [5.0, 6.0, 7.0])


def test_resolve_external_sdf_from_dir():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        target_sdf = d / "PPARG_1zgy_all.sdf"
        target_sdf.write_text(SAMPLE_AROMATIC_V2000_SDF)
        found = resolve_external_sdf_for_inp(str(d), Path("/any/PPARG_1zgy_std_opls4.inp"))
        assert found == target_sdf


def test_sort_and_filter_retains_top_ml_poses_across_energy_window():
    complexes = [
        {"id": "ml0_crystal", "stage1_rank": 0, "prime_energy": -1000.0},
        {"id": "ml1_near", "stage1_rank": 1, "prime_energy": -1010.0},
        {"id": "ml2", "stage1_rank": 2, "prime_energy": -1005.0},
        {"id": "ml3", "stage1_rank": 3, "prime_energy": -995.0},
        {"id": "ml4", "stage1_rank": 4, "prime_energy": -990.0},
        {"id": "ml5_loose_decoy", "stage1_rank": 5, "prime_energy": -1060.0},
        {"id": "ml6_bad", "stage1_rank": 6, "prime_energy": -950.0},
    ]
    grid_kept = filter_refined_complexes(complexes, "30.0", is_ml_engine=False)
    assert [x["id"] for x in grid_kept] == ["ml5_loose_decoy"]

    ml_kept = filter_refined_complexes(complexes, "30.0", is_ml_engine=True, min_ml_top_k=5)
    ml_ids = {x["id"] for x in ml_kept}
    assert "ml0_crystal" in ml_ids
    assert "ml5_loose_decoy" in ml_ids
    assert "ml6_bad" not in ml_ids
    assert len(ml_kept) == 6

    ml_cap = filter_refined_complexes(complexes, "4#", is_ml_engine=True, min_ml_top_k=5)
    assert len(ml_cap) == 4
    assert {"ml0_crystal", "ml1_near", "ml2", "ml3"} == {x["id"] for x in ml_cap}


if __name__ == "__main__":
    test_cli_new_ml_engines_and_stage3_mode()
    test_v2000_sdf_parser_handles_aromatic_bonds_and_props()
    test_resolve_external_sdf_from_dir()
    test_sort_and_filter_retains_top_ml_poses_across_energy_window()
    print("ALL ML ENGINE TESTS PASSED")
