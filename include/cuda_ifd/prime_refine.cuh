#pragma once
#include "cuda_ifd/types.h"

namespace cuda_ifd {

// Rotamer packing (Prime SIDE_PRED) on GPU across B complexes simultaneously!
struct RotamerResidueSpec {
    int32_t res_id;
    int32_t n_rotamers;
    int32_t n_atoms;        // atoms in this sidechain (replaced when rotamer selected)
    int32_t atom_list_off;  // offset into global atom_indices array
    int32_t coord_off;      // offset into rotamer_coords [n_rotamers * n_atoms * 3]
    int32_t prior_off;      // offset into rotamer_priors [n_rotamers] (-RT ln(freq))
};

// Evaluates self + pairwise rotamer interaction matrices and runs GPU multi-pass coordinate descent
// across batch_size complexes simultaneously!
int rotamer_pack_batch_gpu(
    int32_t batch_size,
    int32_t n_atoms,
    const NonbondAtom* h_atoms,                // [n_atoms]
    const int32_t* h_excl_offsets,             // [n_atoms + 1]
    const int32_t* h_excl_atoms,               // [n_excl_total]
    int32_t n_excl_total,
    double* h_coords_batch,                    // [batch_size * n_atoms * 3], updated in-place!
    int32_t n_rot_residues,
    const RotamerResidueSpec* h_res_specs,     // [n_rot_residues] (same residue list or union)
    const int32_t* h_res_active_batch,         // [batch_size * n_rot_residues] 1=active in complex b
    const int32_t* h_atom_indices,             // flat sidechain atom indices
    const double* h_rot_coords,                // flat rotamer coords (in complex frame)
    const double* h_rot_priors,                // flat prior energies
    int32_t n_passes,                          // e.g. 3 passes of coordinate descent
    int32_t device_id,
    int32_t* h_selected_rotamers_out           // [batch_size * n_rot_residues]
);

// Fast GPU-resident FP32/mixed-precision active-site L-BFGS (20x faster than FP64 on RTX 4090!)
// Final energies are evaluated in exact FP64 OPLS + VSGB 2.1.
int minimize_batch_fast_gpu(
    const ForceFieldData& ff,
    int32_t batch_size,
    double* h_coords_batch,
    const int32_t* h_mobile_batch,
    const double* h_ref_batch,
    const int32_t* h_heavy_mask,
    const MinimizationConfig& cfg,
    EnergyBreakdown* h_energies_out
);

} // namespace cuda_ifd
