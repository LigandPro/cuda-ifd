#include "cuda_ifd/opls_vsgb.cuh"
#include "cuda_ifd/sasa_flex.cuh"
#include "cuda_ifd/glide_grid_dock.cuh"
#include "cuda_ifd/prime_refine.cuh"

extern "C" {

int cuda_ifd_eval_opls_vsgb(
    const cuda_ifd::ForceFieldData* ff,
    const double* h_coords,
    int32_t use_vsgb,
    double ext_dielectric,
    double np_gamma,
    double nb_cutoff,
    double restraint_k,
    const double* h_ref_coords,
    const int32_t* h_restr_mask,
    int32_t device_id,
    cuda_ifd::EnergyBreakdown* h_energy,
    double* h_forces
) {
    return cuda_ifd::eval_opls_vsgb_gpu(
        *ff, h_coords, use_vsgb, ext_dielectric, np_gamma, nb_cutoff,
        restraint_k, h_ref_coords, h_restr_mask, device_id, h_energy, h_forces
    );
}

int cuda_ifd_minimize_batch(
    const cuda_ifd::ForceFieldData* ff,
    int32_t batch_size,
    double* h_coords_batch,
    const int32_t* h_mobile_batch,
    const double* h_ref_batch,
    const int32_t* h_heavy_mask,
    const cuda_ifd::MinimizationConfig* cfg,
    cuda_ifd::EnergyBreakdown* h_energies_out
) {
    return cuda_ifd::minimize_batch_gpu(
        *ff, batch_size, h_coords_batch, h_mobile_batch, h_ref_batch,
        h_heavy_mask, *cfg, h_energies_out
    );
}

int cuda_ifd_minimize_batch_fast(
    const cuda_ifd::ForceFieldData* ff,
    int32_t batch_size,
    double* h_coords_batch,
    const int32_t* h_mobile_batch,
    const double* h_ref_batch,
    const int32_t* h_heavy_mask,
    const cuda_ifd::MinimizationConfig* cfg,
    cuda_ifd::EnergyBreakdown* h_energies_out
) {
    return cuda_ifd::minimize_batch_fast_gpu(
        *ff, batch_size, h_coords_batch, h_mobile_batch, h_ref_batch,
        h_heavy_mask, *cfg, h_energies_out
    );
}

int cuda_ifd_rotamer_pack_batch(
    int32_t batch_size,
    int32_t n_atoms,
    const cuda_ifd::NonbondAtom* h_atoms,
    const int32_t* h_excl_offsets,
    const int32_t* h_excl_atoms,
    int32_t n_excl_total,
    double* h_coords_batch,
    int32_t n_rot_residues,
    const cuda_ifd::RotamerResidueSpec* h_res_specs,
    const int32_t* h_res_active_batch,
    const int32_t* h_atom_indices,
    const double* h_rot_coords,
    const double* h_rot_priors,
    int32_t n_passes,
    int32_t device_id,
    int32_t* h_selected_rotamers_out
) {
    return cuda_ifd::rotamer_pack_batch_gpu(
        batch_size, n_atoms, h_atoms, h_excl_offsets, h_excl_atoms, n_excl_total,
        h_coords_batch, n_rot_residues, h_res_specs, h_res_active_batch,
        h_atom_indices, h_rot_coords, h_rot_priors, n_passes, device_id, h_selected_rotamers_out
    );
}

int cuda_ifd_compute_sasa(
    int32_t n_atoms,
    const double* h_coords,
    const double* h_radii,
    double probe_radius,
    int32_t n_sphere_points,
    int32_t device_id,
    double* h_sasa_out
) {
    return cuda_ifd::compute_sasa_gpu(
        n_atoms, h_coords, h_radii, probe_radius, n_sphere_points, device_id, h_sasa_out
    );
}

int cuda_ifd_compute_pairwise_rmsd(
    int32_t n_poses,
    int32_t n_atoms,
    const double* h_poses,
    int32_t device_id,
    double* h_rmsd_matrix
) {
    return cuda_ifd::compute_pairwise_rmsd_gpu(
        n_poses, n_atoms, h_poses, device_id, h_rmsd_matrix
    );
}

int cuda_ifd_build_receptor_grids(
    int32_t batch_size,
    int32_t n_rec_atoms,
    const cuda_ifd::ReceptorGridAtom* h_rec_atoms_batch,
    const cuda_ifd::GridSpec* h_specs,
    int32_t device_id,
    float* h_grids_out
) {
    return cuda_ifd::build_receptor_grids_gpu(
        batch_size, n_rec_atoms, h_rec_atoms_batch, h_specs, device_id, h_grids_out
    );
}

int cuda_ifd_dock_ligand_batch(
    int32_t batch_size,
    int32_t n_rec_atoms,
    const cuda_ifd::ReceptorGridAtom* h_rec_atoms_batch,
    const cuda_ifd::GridSpec* h_specs,
    int32_t n_lig_atoms,
    const cuda_ifd::LigandDockAtom* h_lig_atoms,
    int32_t n_rot_bonds,
    const cuda_ifd::RotatableBond* h_rot_bonds,
    const int32_t* h_rot_atom_lists,
    int32_t n_rot_atom_total,
    int32_t n_lig_excl_total,
    const int32_t* h_lig_excl_offsets,
    const int32_t* h_lig_excl_atoms,
    const cuda_ifd::DockConfig* h_cfgs,
    double* h_out_coords,
    cuda_ifd::DockPoseScore* h_out_scores,
    int32_t* h_out_counts
) {
    return cuda_ifd::dock_ligand_batch_gpu(
        batch_size, n_rec_atoms, h_rec_atoms_batch, h_specs,
        n_lig_atoms, h_lig_atoms, n_rot_bonds, h_rot_bonds,
        h_rot_atom_lists, n_rot_atom_total, n_lig_excl_total,
        h_lig_excl_offsets, h_lig_excl_atoms, h_cfgs,
        h_out_coords, h_out_scores, h_out_counts
    );
}

} // extern "C"
