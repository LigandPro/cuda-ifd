import ctypes
import os
from pathlib import Path
import numpy as np


class StretchTerm(ctypes.Structure):
    _fields_ = [
        ("i", ctypes.c_int32),
        ("j", ctypes.c_int32),
        ("k", ctypes.c_double),
        ("r0", ctypes.c_double),
    ]


class BendTerm(ctypes.Structure):
    _fields_ = [
        ("i", ctypes.c_int32),
        ("j", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("k_theta", ctypes.c_double),
        ("theta0", ctypes.c_double),
    ]


class TorsionTerm(ctypes.Structure):
    _fields_ = [
        ("i", ctypes.c_int32),
        ("j", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("l", ctypes.c_int32),
        ("v1", ctypes.c_double),
        ("v2", ctypes.c_double),
        ("v3", ctypes.c_double),
        ("v4", ctypes.c_double),
    ]


class ImproperTerm(ctypes.Structure):
    _fields_ = [
        ("i", ctypes.c_int32),
        ("j", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("l", ctypes.c_int32),
        ("v2", ctypes.c_double),
    ]


class Pair14Term(ctypes.Structure):
    _fields_ = [("i", ctypes.c_int32), ("j", ctypes.c_int32)]


class NonbondAtom(ctypes.Structure):
    _fields_ = [
        ("sigma", ctypes.c_double),
        ("epsilon", ctypes.c_double),
        ("charge", ctypes.c_double),
        ("vdw_scale", ctypes.c_double),
        ("gb_radius", ctypes.c_double),
        ("gb_scale", ctypes.c_double),
        ("vd_eps_in", ctypes.c_double),
        ("is_mobile", ctypes.c_int32),
    ]


class EnergyBreakdown(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_double),
        ("stretch", ctypes.c_double),
        ("bend", ctypes.c_double),
        ("torsion", ctypes.c_double),
        ("improper", ctypes.c_double),
        ("vdw14", ctypes.c_double),
        ("elec14", ctypes.c_double),
        ("vdw", ctypes.c_double),
        ("elec", ctypes.c_double),
        ("gb_solv", ctypes.c_double),
        ("np_solv", ctypes.c_double),
        ("restraint", ctypes.c_double),
    ]

    def to_dict(self):
        return {name: getattr(self, name) for name, _ in self._fields_}


class ForceFieldData(ctypes.Structure):
    _fields_ = [
        ("n_atoms", ctypes.c_int32),
        ("n_stretch", ctypes.c_int32),
        ("n_bend", ctypes.c_int32),
        ("n_torsion", ctypes.c_int32),
        ("n_improper", ctypes.c_int32),
        ("n_pair14", ctypes.c_int32),
        ("n_excl_total", ctypes.c_int32),
        ("atoms", ctypes.POINTER(NonbondAtom)),
        ("stretches", ctypes.POINTER(StretchTerm)),
        ("bends", ctypes.POINTER(BendTerm)),
        ("torsions", ctypes.POINTER(TorsionTerm)),
        ("impropers", ctypes.POINTER(ImproperTerm)),
        ("pairs14", ctypes.POINTER(Pair14Term)),
        ("excl_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("excl_atoms", ctypes.POINTER(ctypes.c_int32)),
    ]


class MinimizationConfig(ctypes.Structure):
    _fields_ = [
        ("max_iters", ctypes.c_int32),
        ("grad_tol", ctypes.c_double),
        ("rmsd_limit", ctypes.c_double),
        ("restraint_k", ctypes.c_double),
        ("use_vsgb", ctypes.c_int32),
        ("ext_dielectric", ctypes.c_double),
        ("np_gamma", ctypes.c_double),
        ("nb_cutoff", ctypes.c_double),
        ("lbfgs_m", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class GridSpec(ctypes.Structure):
    _fields_ = [
        ("origin_x", ctypes.c_float),
        ("origin_y", ctypes.c_float),
        ("origin_z", ctypes.c_float),
        ("spacing", ctypes.c_float),
        ("nx", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("nz", ctypes.c_int32),
        ("recep_vscale", ctypes.c_float),
        ("recep_ccut", ctypes.c_float),
        ("use_per_atom_scale", ctypes.c_int32),
        ("cv_cutoff", ctypes.c_float),
    ]


class ReceptorGridAtom(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("sigma", ctypes.c_float),
        ("epsilon", ctypes.c_float),
        ("charge", ctypes.c_float),
        ("atom_vscale", ctypes.c_float),
        ("hbond_role", ctypes.c_int32),
        ("lipo_weight", ctypes.c_float),
        ("hx", ctypes.c_float),
        ("hy", ctypes.c_float),
        ("hz", ctypes.c_float),
    ]


class LigandDockAtom(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_float),
        ("y0", ctypes.c_float),
        ("z0", ctypes.c_float),
        ("sigma", ctypes.c_float),
        ("epsilon", ctypes.c_float),
        ("charge", ctypes.c_float),
        ("vdw_scale", ctypes.c_float),
        ("hbond_role", ctypes.c_int32),
        ("lipo_weight", ctypes.c_float),
        ("is_heavy", ctypes.c_int32),
    ]


class RotatableBond(ctypes.Structure):
    _fields_ = [
        ("atom_a", ctypes.c_int32),
        ("atom_b", ctypes.c_int32),
        ("mask_offset", ctypes.c_int32),
        ("mask_len", ctypes.c_int32),
    ]


class DockConfig(ctypes.Structure):
    _fields_ = [
        ("inner_cx", ctypes.c_float),
        ("inner_cy", ctypes.c_float),
        ("inner_cz", ctypes.c_float),
        ("inner_half_x", ctypes.c_float),
        ("inner_half_y", ctypes.c_float),
        ("inner_half_z", ctypes.c_float),
        ("lig_vscale", ctypes.c_float),
        ("lig_ccut", ctypes.c_float),
        ("cv_cutoff", ctypes.c_float),
        ("n_init_poses", ctypes.c_int32),
        ("n_refine_poses", ctypes.c_int32),
        ("n_out_poses", ctypes.c_int32),
        ("min_steps", ctypes.c_int32),
        ("rmsd_dedup", ctypes.c_float),
        ("n_rotatable_penalty", ctypes.c_int32),
        ("seed", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
    ]


class DockPoseScore(ctypes.Structure):
    _fields_ = [
        ("gscore", ctypes.c_float),
        ("ecoul", ctypes.c_float),
        ("evdw", ctypes.c_float),
        ("ehbond", ctypes.c_float),
        ("elipo", ctypes.c_float),
        ("emetal", ctypes.c_float),
        ("erotb", ctypes.c_float),
        ("einternal", ctypes.c_float),
        ("emodel", ctypes.c_float),
    ]

    def to_dict(self):
        return {name: float(getattr(self, name)) for name, _ in self._fields_}


class RotamerResidueSpec(ctypes.Structure):
    _fields_ = [
        ("res_id", ctypes.c_int32),
        ("n_rotamers", ctypes.c_int32),
        ("n_atoms", ctypes.c_int32),
        ("atom_list_off", ctypes.c_int32),
        ("coord_off", ctypes.c_int32),
        ("prior_off", ctypes.c_int32),
    ]


_LIB = None


def load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    env_lib = os.environ.get("CUDA_IFD_LIB")
    candidates = [
        Path(env_lib) if env_lib else None,
        Path(__file__).resolve().parent.parent / "build" / "libcuda_ifd.so",
        Path(__file__).resolve().parent / "libcuda_ifd.so",
    ]
    lib_path = next((p for p in candidates if p is not None and p.exists()), None)
    if lib_path is None:
        raise FileNotFoundError(
            "libcuda_ifd.so not found. Build with CMake/Ninja or set CUDA_IFD_LIB."
        )
    lib = ctypes.CDLL(str(lib_path))

    lib.cuda_ifd_eval_opls_vsgb.argtypes = [
        ctypes.POINTER(ForceFieldData),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.POINTER(EnergyBreakdown), ctypes.POINTER(ctypes.c_double),
    ]
    lib.cuda_ifd_eval_opls_vsgb.restype = ctypes.c_int

    for fn_name in ("cuda_ifd_minimize_batch", "cuda_ifd_minimize_batch_fast"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.POINTER(ForceFieldData),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(MinimizationConfig),
            ctypes.POINTER(EnergyBreakdown),
        ]
        fn.restype = ctypes.c_int

    lib.cuda_ifd_rotamer_pack_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(NonbondAtom),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32, ctypes.POINTER(RotamerResidueSpec),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cuda_ifd_rotamer_pack_batch.restype = ctypes.c_int

    lib.cuda_ifd_compute_sasa.argtypes = [
        ctypes.c_int32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_double),
    ]
    lib.cuda_ifd_compute_sasa.restype = ctypes.c_int

    lib.cuda_ifd_compute_pairwise_rmsd.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32, ctypes.POINTER(ctypes.c_double),
    ]
    lib.cuda_ifd_compute_pairwise_rmsd.restype = ctypes.c_int

    lib.cuda_ifd_dock_ligand_batch.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ReceptorGridAtom), ctypes.POINTER(GridSpec),
        ctypes.c_int32, ctypes.POINTER(LigandDockAtom),
        ctypes.c_int32, ctypes.POINTER(RotatableBond),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(DockConfig),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(DockPoseScore), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cuda_ifd_dock_ligand_batch.restype = ctypes.c_int

    _LIB = lib
    return lib


class CudaForceField:
    def __init__(
        self, atoms_arr, stretches_arr, bends_arr, torsions_arr,
        impropers_arr, pairs14_arr, excl_offsets: np.ndarray, excl_atoms: np.ndarray,
    ):
        self.atoms_arr = atoms_arr
        self.stretches_arr = stretches_arr
        self.bends_arr = bends_arr
        self.torsions_arr = torsions_arr
        self.impropers_arr = impropers_arr
        self.pairs14_arr = pairs14_arr
        self.excl_offsets = np.ascontiguousarray(excl_offsets, dtype=np.int32)
        self.excl_atoms = np.ascontiguousarray(excl_atoms, dtype=np.int32)

        self.struct = ForceFieldData(
            n_atoms=len(atoms_arr),
            n_stretch=len(stretches_arr),
            n_bend=len(bends_arr),
            n_torsion=len(torsions_arr),
            n_improper=len(impropers_arr),
            n_pair14=len(pairs14_arr),
            n_excl_total=len(self.excl_atoms),
            atoms=atoms_arr,
            stretches=stretches_arr if len(stretches_arr) else None,
            bends=bends_arr if len(bends_arr) else None,
            torsions=torsions_arr if len(torsions_arr) else None,
            impropers=impropers_arr if len(impropers_arr) else None,
            pairs14=pairs14_arr if len(pairs14_arr) else None,
            excl_offsets=self.excl_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            excl_atoms=self.excl_atoms.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if len(self.excl_atoms) else None,
        )

    def eval_gpu(
        self, coords: np.ndarray, use_vsgb: int = 0, ext_dielectric: float = 80.0,
        np_gamma: float = 0.00542, nb_cutoff: float = 0.0, restraint_k: float = 0.0,
        ref_coords=None, restr_mask=None, device_id: int = 3,
    ):
        lib = load_lib()
        c = np.ascontiguousarray(coords, dtype=np.float64)
        forces = np.zeros_like(c)
        eb = EnergyBreakdown()
        ref_ptr = None
        if ref_coords is not None:
            rc = np.ascontiguousarray(ref_coords, dtype=np.float64)
            ref_ptr = rc.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        mask_ptr = None
        if restr_mask is not None:
            rm = np.ascontiguousarray(restr_mask, dtype=np.int32)
            mask_ptr = rm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        rc_code = lib.cuda_ifd_eval_opls_vsgb(
            ctypes.byref(self.struct),
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(use_vsgb), float(ext_dielectric), float(np_gamma), float(nb_cutoff), float(restraint_k),
            ref_ptr, mask_ptr, int(device_id), ctypes.byref(eb),
            forces.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc_code != 0:
            raise RuntimeError(f"cuda_ifd_eval_opls_vsgb failed with {rc_code}")
        return eb.to_dict(), forces

    def minimize_batch_gpu(
        self, coords_batch: np.ndarray, mobile_batch=None, ref_batch=None, heavy_mask=None,
        max_iters: int = 150, grad_tol: float = 0.05, rmsd_limit: float = 0.0, restraint_k: float = 0.0,
        use_vsgb: int = 1, ext_dielectric: float = 80.0, np_gamma: float = 0.00542,
        nb_cutoff: float = 14.0, lbfgs_m: int = 8, device_id: int = 3, fast: bool = True,
    ):
        lib = load_lib()
        cb = np.ascontiguousarray(coords_batch, dtype=np.float64).copy()
        batch_size = cb.shape[0]
        mob_ptr = None
        if mobile_batch is not None:
            mb = np.ascontiguousarray(mobile_batch, dtype=np.int32)
            mob_ptr = mb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        ref_ptr = None
        if ref_batch is not None:
            rb = np.ascontiguousarray(ref_batch, dtype=np.float64)
            ref_ptr = rb.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        hvy_ptr = None
        if heavy_mask is not None:
            hm = np.ascontiguousarray(heavy_mask, dtype=np.int32)
            hvy_ptr = hm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        cfg = MinimizationConfig(
            max_iters=max_iters, grad_tol=grad_tol, rmsd_limit=rmsd_limit, restraint_k=restraint_k,
            use_vsgb=use_vsgb, ext_dielectric=ext_dielectric, np_gamma=np_gamma,
            nb_cutoff=nb_cutoff, lbfgs_m=lbfgs_m, device_id=device_id,
        )
        eb_arr = (EnergyBreakdown * batch_size)()
        fn = lib.cuda_ifd_minimize_batch_fast if fast else lib.cuda_ifd_minimize_batch
        rc_code = fn(
            ctypes.byref(self.struct), int(batch_size),
            cb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mob_ptr, ref_ptr, hvy_ptr, ctypes.byref(cfg), eb_arr,
        )
        if rc_code != 0:
            raise RuntimeError(f"minimize_batch failed with {rc_code}")
        return cb, [eb_arr[b].to_dict() for b in range(batch_size)]


def compute_sasa_gpu(coords: np.ndarray, radii: np.ndarray, probe_radius: float = 1.4, n_sphere_points: int = 92, device_id: int = 3) -> np.ndarray:
    lib = load_lib()
    c = np.ascontiguousarray(coords, dtype=np.float64)
    r = np.ascontiguousarray(radii, dtype=np.float64)
    out = np.zeros(len(r), dtype=np.float64)
    rc = lib.cuda_ifd_compute_sasa(
        len(r), c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        r.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(probe_radius), int(n_sphere_points), int(device_id),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_ifd_compute_sasa failed with {rc}")
    return out


def compute_pairwise_rmsd_gpu(poses: np.ndarray, device_id: int = 3) -> np.ndarray:
    lib = load_lib()
    p = np.ascontiguousarray(poses, dtype=np.float64)
    n_poses, n_atoms, _ = p.shape
    out = np.zeros((n_poses, n_poses), dtype=np.float64)
    rc = lib.cuda_ifd_compute_pairwise_rmsd(
        n_poses, n_atoms, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(device_id), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"cuda_ifd_compute_pairwise_rmsd failed with {rc}")
    return out
