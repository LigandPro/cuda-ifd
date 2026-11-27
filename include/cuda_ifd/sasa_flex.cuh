#pragma once
#include <cstdint>

namespace cuda_ifd {

int compute_sasa_gpu(
    int32_t n_atoms,
    const double* h_coords,
    const double* h_radii,
    double probe_radius,
    int32_t n_sphere_points,
    int32_t device_id,
    double* h_sasa_out
);

int compute_pairwise_rmsd_gpu(
    int32_t n_poses,
    int32_t n_atoms,
    const double* h_poses,
    int32_t device_id,
    double* h_rmsd_matrix
);

} // namespace cuda_ifd
