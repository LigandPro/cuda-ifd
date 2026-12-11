"""Comprehensive unit tests for CLI, medchem .inp, constraints, membrane, covalent IFD, and OPLS4 modes."""
import json
import tempfile
from pathlib import Path
import numpy as np

from cuda_ifd.cli import parse_schrodinger_args
from cuda_ifd.inp_parser import parse_ifd_inp
from cuda_ifd.ff_extract import resolve_opls_version
from cuda_ifd.stages.flex_trim import _parse_res_token
from cuda_ifd.stages.constraints import (
    parse_constraints_from_stage,
    evaluate_and_filter_poses_with_constraints,
)
from cuda_ifd.stages.membrane import (
    MembraneSpec,
    detect_membrane_spec,
    compute_membrane_slab_fraction,
    apply_membrane_to_dielectrics,
)
from cuda_ifd.stages.covalent import (
    parse_covalent_spec,
    ideal_bond_length,
)


def test_cli_schrodinger_flags():
    args = parse_schrodinger_args([
        "/tmp/ligand_1.inp",
        "-NGLIDECPU", "4",
        "-NPRIMECPU", "8",
        "-SUBHOST", "localhost",
        "-WAIT",
    ])
    assert args.inp_files == ["/tmp/ligand_1.inp"]
    assert args.gpu == 0
    assert args.scoring_mode == "auto"
    assert args.n_glide_cpus == 4
    assert args.n_prime_cpus == 8

    args_fast = parse_schrodinger_args(["--fast", "-GPU", "2", "a.inp", "b.inp"])
    assert args_fast.scoring_mode == "gpu"
    assert args_fast.gpu == 2
    assert args_fast.inp_files == ["a.inp", "b.inp"]

    args_exact = parse_schrodinger_args(["--exact-opls4", "-JOBNAME", "testjob", "a.inp"])
    assert args_exact.scoring_mode == "exact"
    assert args_exact.jobname == "testjob"

    args_cfg = parse_schrodinger_args([
        "--glide",
        "--refine-engine", "prime",
        "--refine-distance", "6.5",
        "--refine-backbone",
        "--refine-passes", "2",
        "a.inp",
    ])
    assert args_cfg.dock_engine == "glide"
    assert args_cfg.refine_engine == "prime"
    assert abs(args_cfg.refine_distance - 6.5) < 1e-9
    assert args_cfg.refine_backbone is True
    assert args_cfg.refine_passes == 2

    args_none = parse_schrodinger_args(["--dock-engine", "glide", "--refine-engine", "none", "a.inp"])
    assert args_none.dock_engine == "glide"
    assert args_none.refine_engine == "none"

    args_matcha = parse_schrodinger_args([
        "--matcha",
        "--matcha-scorer", "none",
        "--matcha-filters",
        "--matcha-gnina-workers", "6",
        "a.inp", "b.inp",
    ])
    assert args_matcha.dock_engine == "matcha"
    assert args_matcha.matcha_scorer == "none"
    assert args_matcha.matcha_filters is True
    assert args_matcha.matcha_gnina_workers == 6

    args_min = parse_schrodinger_args(["--matcha", "--matcha-minimize", "--matcha-skip-filters", "a.inp"])
    assert args_min.matcha_scorer == "gnina"
    assert args_min.matcha_filters is False

    args_nognina = parse_schrodinger_args(["--matcha", "--matcha-no-gnina", "a.inp"])
    assert args_nognina.matcha_scorer == "none"


def test_medchem_inp_format():
    medchem_inp = """INPUT_FILE\t/tmp/6LUD.sdf

STAGE TRIM_SIDECHAINS
  RESIDUES AUTO
  METHOD BFACTOR
  BINDING_SITE A:1101
  DISTANCE_CUTOFF 5.0
  BFACTOR_CUTOFF 40.0
  MAX_RESIDUES 3

STAGE GLIDE_DOCKING2
  BINDING_SITE ligand A:1101
  LIGAND_FILE /tmp/ligand_1.sdf
  DOCKING_POSES_PER_LIG 20
  DOCKING_FORCEFIELD OPLS4

STAGE SORT_AND_FILTER
  POSE_FILTER r_psp_Prime_Energy
  POSE_KEEP 20#
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "lig1.inp"
        p.write_text(medchem_inp)
        spec = parse_ifd_inp(str(p))
    assert spec.input_files == ["/tmp/6LUD.sdf"]
    assert spec.stages[0].params["BINDING_SITE"] == "A:1101"
    assert spec.stages[0].params["MAX_RESIDUES"] == "3"
    assert spec.stages[2].params["POSE_KEEP"] == "20#"


def test_constraints_parsing_and_filtering():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cfile = td_p / "cons.con"
        cfile.write_text("HBOND hinge A:83:O 3.2\nPOSITIONAL ring 1.0 2.0 3.0 1.5\n")
        cfg = parse_constraints_from_stage(
            {
                "GRIDGEN_CONSTRAINT_FILE": "cons.con",
                "DOCKING_NREQUIRED_CONS": "1",
                "DOCKING_CORE_RESTRAIN": "yes",
                "DOCKING_CORE_POS_MAX_RMSD": "1.2",
            },
            td_p,
        )
        assert cfg.is_active()
        assert len(cfg.hbond_constraints) == 1
        assert cfg.hbond_constraints[0].atom_spec == "A:83:O"
        assert len(cfg.pos_constraints) == 1
        assert cfg.core_restrain is True
        assert abs(cfg.core_pos_max_rmsd - 1.2) < 1e-9

        # JSON constraint file
        jfile = td_p / "cons.json"
        jfile.write_text(json.dumps({"constraints": [{"type": "positional", "xyz": [0, 0, 0], "radius": 2.0}]}))
        cfg2 = parse_constraints_from_stage({"CONSTRAINT_FILE": str(jfile)}, td_p)
        assert len(cfg2.pos_constraints) == 1

    # Mock receptor & ligand structures to verify constraint filtering
    class _Atom:
        def __init__(self, idx, ch, rnum, name, z, xyz):
            self.index = idx
            self.chain = ch
            self.resnum = rnum
            self.pdbname = name
            self.atomic_number = z
            self.x, self.y, self.z = xyz
            self.bonded_atoms = []

    class _St:
        def __init__(self, atoms):
            self.atom = [None] + atoms
            self.atom_total = len(atoms)
        def __iter__(self):
            return iter(self.atom[1:])
        def getXYZ(self):
            return np.array([[a.x, a.y, a.z] for a in self.atom[1:]], dtype=np.float64)

    class _Rec(_St):
        @property
        def atom(self):
            return self._atoms
        @atom.setter
        def atom(self, v):
            self._atoms = v

    # Patch iterable .atom properly via lightweight helper
    class _AtomSeq(list):
        def __getitem__(self, idx):
            return super().__getitem__(idx - 1)

    rec = _St([])
    rec.atom = _AtomSeq([_Atom(1, "A", 83, "O", 8, (0.0, 0.0, 0.0))])
    rec.atom_total = 1
    lig = _St([])
    lig.atom = _AtomSeq([_Atom(1, "Z", 999, "N1", 7, (0.0, 0.0, 2.8))])
    lig.atom_total = 1

    cfg_hb = parse_constraints_from_stage({"HBOND_CONSTRAINTS": "A:83:O"}, Path("."))
    poses = [
        {"coords": np.array([[0.0, 0.0, 8.0]]), "score": {"gscore": -9.0}},
        {"coords": np.array([[0.0, 0.0, 2.8]]), "score": {"gscore": -7.5}},
    ]
    filt = evaluate_and_filter_poses_with_constraints(poses, rec, lig, cfg_hb)
    assert len(filt) == 1
    assert filt[0]["constraints_met"] == 1
    assert np.allclose(filt[0]["coords"], [[0.0, 0.0, 2.8]])


def test_membrane_slab():
    class _DummySt:
        property = {"r_psp_Membrane_z_min": -12.0, "r_psp_Membrane_z_max": 12.0}
        atom = []
    spec = detect_membrane_spec(_DummySt(), {"USE_MEMBRANE": "yes"})
    assert spec.enabled and spec.z_min == -12.0 and spec.z_max == 12.0

    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 25.0]])
    frac = compute_membrane_slab_fraction(coords, spec)
    assert frac[0] > 0.99 and frac[1] < 0.01

    eps, gb = apply_membrane_to_dielectrics(coords, np.ones(2), np.array([0.8, 0.8]), spec)
    assert eps[0] > 1.9 and abs(eps[1] - 1.0) < 0.02
    assert gb[0] < 0.2 and gb[1] > 0.78


def test_covalent_spec():
    cs = parse_covalent_spec(
        {"COVALENT_RESIDUE": "A:145", "COVALENT_LIGAND_ATOM": "7", "REACTION_SMARTS": "[CH2]=[CH]C(=O)N"},
        stage_kind="COVALENT_DOCKING",
    )
    assert cs.enabled
    assert cs.residue_spec == "A:145"
    assert cs.ligand_atom_idx == 6
    assert abs(ideal_bond_length(6, 16, cs) - 1.82) < 1e-6


def test_res_token_and_opls_fallback():
    assert _parse_res_token("A:1101") == ("A", 1101, "")
    assert _parse_res_token(":400") == ("", 400, "")
    assert _parse_res_token("A:10B") == ("A", 10, "B")
    assert resolve_opls_version("OPLS4", strict=False) == "OPLS_2005"
    assert resolve_opls_version("OPLS_2005", strict=True) == "OPLS_2005"


if __name__ == "__main__":
    test_cli_schrodinger_flags()
    test_medchem_inp_format()
    test_constraints_parsing_and_filtering()
    test_membrane_slab()
    test_covalent_spec()
    test_res_token_and_opls_fallback()
    print("ALL FULL-FEATURE TESTS PASSED")
