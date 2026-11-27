#pragma once
#include "cuda_ifd/types.h"

namespace cuda_ifd {

int eval_opls_vsgb_gpu(
    const ForceFieldData& ff,
    const double* h_coords,
    int32_t use_vsgb,
    double ext_dielectric,
    double np_gamma,
    double nb_cutoff,
    double restraint_k,
    const double* h_ref_coords,
    const int32_t* h_restr_mask,
    int32_t device_id,
    EnergyBreakdown* h_energy,
    double* h_forces
);

int minimize_batch_gpu(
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
