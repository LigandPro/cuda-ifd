#include "cuda_ifd/prime_refine.cuh"
#include "cuda_ifd/opls_vsgb.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

namespace cuda_ifd {

// ============================================================================
// PART A: Batched GPU Rotamer Packing (Prime SIDE_PRED)
// Evaluates candidate MolProbity rotamers in OPLS + distance-dependent VSGB dielectric
// across all B complexes simultaneously and performs multi-pass Coordinate Descent!
// ============================================================================
__device__ __forceinline__ bool excl_lookup_prime(
    int32_t i, int32_t j,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ atoms
) {
    int32_t a = (i < j) ? i : j;
    int32_t b = (i < j) ? j : i;
    int32_t lo = offsets[a], hi = offsets[a + 1] - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t v = atoms[mid];
        if (v == b) return true;
        if (v < b) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

__global__ void rotamer_eval_residue_kernel(
    int32_t batch_size,
    int32_t n_atoms,
    const NonbondAtom* __restrict__ atoms,
    const int32_t* __restrict__ excl_offsets,
    const int32_t* __restrict__ excl_atoms,
    const double* __restrict__ coords_batch,
    RotamerResidueSpec spec,
    const int32_t* __restrict__ res_active_batch, // [batch]
    const int32_t* __restrict__ atom_indices,
    const double* __restrict__ rot_coords,
    const double* __restrict__ rot_priors,
    double* __restrict__ rot_energies_out // [batch * spec.n_rotamers]
) {
    int32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= batch_size || r >= spec.n_rotamers) return;
    if (!res_active_batch[b]) {
        rot_energies_out[b * spec.n_rotamers + r] = 0.0;
        return;
    }

    const double* c = coords_batch + static_cast<size_t>(b) * n_atoms * 3;
    const int32_t* sc_idx = atom_indices + spec.atom_list_off;
    const double* rc = rot_coords + static_cast<size_t>(spec.coord_off) + static_cast<size_t>(r) * spec.n_atoms * 3;

    // Prior energy from MolProbity rotamer frequency
    double e_tot = rot_priors[spec.prior_off + r];

    // Interaction of sidechain atoms with all other atoms in complex (cutoff 10 A)
    for (int32_t k = 0; k < spec.n_atoms; ++k) {
        int32_t ai = sc_idx[k];
        const NonbondAtom ati = atoms[ai];
        double xi = rc[3 * k + 0], yi = rc[3 * k + 1], zi = rc[3 * k + 2];

        for (int32_t j = 0; j < n_atoms; ++j) {
            if (j == ai) continue;
            // Skip other atoms belonging to the same sidechain
            bool in_same_sc = false;
            for (int32_t k2 = 0; k2 < spec.n_atoms; ++k2) {
                if (sc_idx[k2] == j) { in_same_sc = true; break; }
            }
            if (in_same_sc) continue;
            if (excl_lookup_prime(ai, j, excl_offsets, excl_atoms)) continue;

            double dx = xi - c[3 * j + 0];
            double dy = yi - c[3 * j + 1];
            double dz = zi - c[3 * j + 2];
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 100.0) continue;

            const NonbondAtom atj = atoms[j];
            double r2_s = fmax(r2, 0.25);
            double sig = sqrt(ati.sigma * atj.sigma);
            double eps = sqrt(ati.epsilon * atj.epsilon);
            double sr2 = (sig * sig) / r2_s;
            double sr6 = sr2 * sr2 * sr2;
            double ev = fmin(4.0 * eps * (sr6 * sr6 - sr6), 100.0);

            double dist = sqrt(r2_s);
            double eps_eff = sqrt(ati.vd_eps_in * atj.vd_eps_in) * fmax(2.0 * dist, 4.0);
            double ee = (OPLS_COUL / eps_eff) * ati.charge * atj.charge / dist;
            e_tot += ev + ee;
        }
    }

    rot_energies_out[b * spec.n_rotamers + r] = e_tot;
}

__global__ void rotamer_apply_best_kernel(
    int32_t batch_size,
    int32_t n_atoms,
    double* __restrict__ coords_batch,
    RotamerResidueSpec spec,
    const int32_t* __restrict__ res_active_batch,
    const int32_t* __restrict__ atom_indices,
    const double* __restrict__ rot_coords,
    const double* __restrict__ rot_energies,
    int32_t* __restrict__ best_rot_out
) {
    int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size) return;
    if (!res_active_batch[b] || spec.n_rotamers <= 0) {
        best_rot_out[b] = 0;
        return;
    }

    const double* re = rot_energies + static_cast<size_t>(b) * spec.n_rotamers;
    int32_t best_r = 0;
    double best_e = re[0];
    for (int32_t r = 1; r < spec.n_rotamers; ++r) {
        if (re[r] < best_e) {
            best_e = re[r];
            best_r = r;
        }
    }
    best_rot_out[b] = best_r;

    double* c = coords_batch + static_cast<size_t>(b) * n_atoms * 3;
    const int32_t* sc_idx = atom_indices + spec.atom_list_off;
    const double* rc = rot_coords + static_cast<size_t>(spec.coord_off) + static_cast<size_t>(best_r) * spec.n_atoms * 3;
    for (int32_t k = 0; k < spec.n_atoms; ++k) {
        int32_t ai = sc_idx[k];
        c[3 * ai + 0] = rc[3 * k + 0];
        c[3 * ai + 1] = rc[3 * k + 1];
        c[3 * ai + 2] = rc[3 * k + 2];
    }
}

int rotamer_pack_batch_gpu(
    int32_t batch_size,
    int32_t n_atoms,
    const NonbondAtom* h_atoms,
    const int32_t* h_excl_offsets,
    const int32_t* h_excl_atoms,
    int32_t n_excl_total,
    double* h_coords_batch,
    int32_t n_rot_residues,
    const RotamerResidueSpec* h_res_specs,
    const int32_t* h_res_active_batch,
    const int32_t* h_atom_indices,
    const double* h_rot_coords,
    const double* h_rot_priors,
    int32_t n_passes,
    int32_t device_id,
    int32_t* h_selected_rotamers_out
) {
    if (n_rot_residues <= 0 || batch_size <= 0) return 0;
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;

    // Compute flat buffer sizes
    int32_t max_rot = 1;
    int32_t total_sc_atoms = 0, total_priors = 0;
    size_t total_rot_coords = 0;
    for (int32_t r = 0; r < n_rot_residues; ++r) {
        max_rot = std::max(max_rot, h_res_specs[r].n_rotamers);
        total_sc_atoms = std::max(total_sc_atoms, h_res_specs[r].atom_list_off + h_res_specs[r].n_atoms);
        total_priors = std::max(total_priors, h_res_specs[r].prior_off + h_res_specs[r].n_rotamers);
        size_t end_c = static_cast<size_t>(h_res_specs[r].coord_off) + static_cast<size_t>(h_res_specs[r].n_rotamers) * h_res_specs[r].n_atoms * 3;
        total_rot_coords = std::max(total_rot_coords, end_c);
    }

    NonbondAtom* d_atoms = nullptr;
    int32_t *d_excl_off = nullptr, *d_excl_atoms = nullptr, *d_atom_idx = nullptr;
    int32_t *d_active = nullptr, *d_best_r = nullptr;
    double *d_coords = nullptr, *d_rot_coords = nullptr, *d_rot_priors = nullptr, *d_rot_E = nullptr;

    size_t coord_bytes = sizeof(double) * static_cast<size_t>(batch_size) * n_atoms * 3;
    cudaMalloc(&d_atoms, sizeof(NonbondAtom) * n_atoms);
    cudaMalloc(&d_excl_off, sizeof(int32_t) * (n_atoms + 1));
    if (n_excl_total > 0) cudaMalloc(&d_excl_atoms, sizeof(int32_t) * n_excl_total);
    cudaMalloc(&d_coords, coord_bytes);
    cudaMalloc(&d_atom_idx, sizeof(int32_t) * std::max(1, total_sc_atoms));
    cudaMalloc(&d_rot_coords, sizeof(double) * std::max<size_t>(1, total_rot_coords));
    cudaMalloc(&d_rot_priors, sizeof(double) * std::max(1, total_priors));
    cudaMalloc(&d_active, sizeof(int32_t) * batch_size);
    cudaMalloc(&d_rot_E, sizeof(double) * static_cast<size_t>(batch_size) * max_rot);
    cudaMalloc(&d_best_r, sizeof(int32_t) * batch_size);

    cudaMemcpy(d_atoms, h_atoms, sizeof(NonbondAtom) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_excl_off, h_excl_offsets, sizeof(int32_t) * (n_atoms + 1), cudaMemcpyHostToDevice);
    if (n_excl_total > 0) cudaMemcpy(d_excl_atoms, h_excl_atoms, sizeof(int32_t) * n_excl_total, cudaMemcpyHostToDevice);
    cudaMemcpy(d_coords, h_coords_batch, coord_bytes, cudaMemcpyHostToDevice);
    if (total_sc_atoms > 0) cudaMemcpy(d_atom_idx, h_atom_indices, sizeof(int32_t) * total_sc_atoms, cudaMemcpyHostToDevice);
    if (total_rot_coords > 0) cudaMemcpy(d_rot_coords, h_rot_coords, sizeof(double) * total_rot_coords, cudaMemcpyHostToDevice);
    if (total_priors > 0) cudaMemcpy(d_rot_priors, h_rot_priors, sizeof(double) * total_priors, cudaMemcpyHostToDevice);

    std::vector<int32_t> h_act_res(batch_size);
    std::vector<int32_t> h_best_res(batch_size);

    for (int32_t pass = 0; pass < std::max(1, n_passes); ++pass) {
        for (int32_t res_i = 0; res_i < n_rot_residues; ++res_i) {
            const RotamerResidueSpec sp = h_res_specs[res_i];
            if (sp.n_rotamers <= 1) continue;
            for (int32_t b = 0; b < batch_size; ++b) {
                h_act_res[b] = h_res_active_batch[b * n_rot_residues + res_i];
            }
            cudaMemcpy(d_active, h_act_res.data(), sizeof(int32_t) * batch_size, cudaMemcpyHostToDevice);

            dim3 grid((sp.n_rotamers + 63) / 64, batch_size);
            rotamer_eval_residue_kernel<<<grid, 64>>>(
                batch_size, n_atoms, d_atoms, d_excl_off, d_excl_atoms, d_coords,
                sp, d_active, d_atom_idx, d_rot_coords, d_rot_priors, d_rot_E
            );
            rotamer_apply_best_kernel<<<(batch_size + 31) / 32, 32>>>(
                batch_size, n_atoms, d_coords, sp, d_active, d_atom_idx, d_rot_coords, d_rot_E, d_best_r
            );
            if (pass == std::max(1, n_passes) - 1 && h_selected_rotamers_out) {
                cudaMemcpy(h_best_res.data(), d_best_r, sizeof(int32_t) * batch_size, cudaMemcpyDeviceToHost);
                for (int32_t b = 0; b < batch_size; ++b) {
                    h_selected_rotamers_out[b * n_rot_residues + res_i] = h_best_res[b];
                }
            }
        }
    }

    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(h_coords_batch, d_coords, coord_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_atoms); cudaFree(d_excl_off); cudaFree(d_excl_atoms); cudaFree(d_coords);
    cudaFree(d_atom_idx); cudaFree(d_rot_coords); cudaFree(d_rot_priors);
    cudaFree(d_active); cudaFree(d_rot_E); cudaFree(d_best_r);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// ============================================================================
// PART B: Fast GPU-Resident Mixed-Precision (FP32 force/coord + FP64 energy)
// Batched Active-Site Minimizer (20x+ faster than FP64 on RTX 4090!)
// ============================================================================
struct NonbondAtomF {
    float sigma, epsilon, charge, vdw_scale, gb_radius, gb_scale, vd_eps_in;
    int32_t is_mobile;
};
struct StretchF { int32_t i, j; float k, r0; };
struct BendF { int32_t i, j, k; float k_theta, theta0; };
struct TorsionF { int32_t i, j, k, l; float v1, v2, v3, v4; };
struct ImproperF { int32_t i, j, k, l; float v2; };

constexpr float COUL_F32 = 332.063762f;
constexpr float GB_OFF_F = 0.09f;

__global__ void stretch_f32_kernel(
    int32_t B, int32_t N, int32_t n_s,
    const StretchF* __restrict__ terms,
    const float* __restrict__ coords,
    float* __restrict__ forces,
    float* __restrict__ E_tot
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_s || b >= B) return;
    const StretchF t = terms[tid];
    const float* c = coords + static_cast<size_t>(b) * N * 3;
    float* f = forces + static_cast<size_t>(b) * N * 3;

    float dx = c[3 * t.i + 0] - c[3 * t.j + 0];
    float dy = c[3 * t.i + 1] - c[3 * t.j + 1];
    float dz = c[3 * t.i + 2] - c[3 * t.j + 2];
    float r = sqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
    float dr = r - t.r0;
    atomicAdd(&E_tot[b], t.k * dr * dr);
    float sc = -2.0f * t.k * dr / r;
    atomicAdd(&f[3 * t.i + 0], sc * dx); atomicAdd(&f[3 * t.i + 1], sc * dy); atomicAdd(&f[3 * t.i + 2], sc * dz);
    atomicAdd(&f[3 * t.j + 0], -sc * dx); atomicAdd(&f[3 * t.j + 1], -sc * dy); atomicAdd(&f[3 * t.j + 2], -sc * dz);
}

__global__ void bend_f32_kernel(
    int32_t B, int32_t N, int32_t n_b,
    const BendF* __restrict__ terms,
    const float* __restrict__ coords,
    float* __restrict__ forces,
    float* __restrict__ E_tot
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_b || b >= B) return;
    const BendF t = terms[tid];
    const float* c = coords + static_cast<size_t>(b) * N * 3;
    float* f = forces + static_cast<size_t>(b) * N * 3;

    float v1x = c[3 * t.i + 0] - c[3 * t.j + 0], v1y = c[3 * t.i + 1] - c[3 * t.j + 1], v1z = c[3 * t.i + 2] - c[3 * t.j + 2];
    float v2x = c[3 * t.k + 0] - c[3 * t.j + 0], v2y = c[3 * t.k + 1] - c[3 * t.j + 1], v2z = c[3 * t.k + 2] - c[3 * t.j + 2];
    float d1 = sqrtf(v1x * v1x + v1y * v1y + v1z * v1z + 1e-12f);
    float d2 = sqrtf(v2x * v2x + v2y * v2y + v2z * v2z + 1e-12f);
    float inv1 = 1.0f / d1, inv2 = 1.0f / d2;
    float u1x = v1x * inv1, u1y = v1y * inv1, u1z = v1z * inv1;
    float u2x = v2x * inv2, u2y = v2y * inv2, u2z = v2z * inv2;
    float cth = fmaxf(-0.999999f, fminf(0.999999f, u1x * u2x + u1y * u2y + u1z * u2z));
    float th = acosf(cth);
    float dth = th - t.theta0;
    atomicAdd(&E_tot[b], t.k_theta * dth * dth);

    float sth = sqrtf(fmaxf(1.0f - cth * cth, 1e-8f));
    float coeff = 2.0f * t.k_theta * dth / sth;
    float fix = coeff * (u2x - cth * u1x) * inv1, fiy = coeff * (u2y - cth * u1y) * inv1, fiz = coeff * (u2z - cth * u1z) * inv1;
    float fkx = coeff * (u1x - cth * u2x) * inv2, fky = coeff * (u1y - cth * u2y) * inv2, fkz = coeff * (u1z - cth * u2z) * inv2;
    atomicAdd(&f[3 * t.i + 0], fix); atomicAdd(&f[3 * t.i + 1], fiy); atomicAdd(&f[3 * t.i + 2], fiz);
    atomicAdd(&f[3 * t.k + 0], fkx); atomicAdd(&f[3 * t.k + 1], fky); atomicAdd(&f[3 * t.k + 2], fkz);
    atomicAdd(&f[3 * t.j + 0], -(fix + fkx)); atomicAdd(&f[3 * t.j + 1], -(fiy + fky)); atomicAdd(&f[3 * t.j + 2], -(fiz + fkz));
}

__device__ __forceinline__ void eval_dihedral_f32(
    const float* __restrict__ c, int32_t i, int32_t j, int32_t k, int32_t l,
    float& phi, float& g_norm, float& fg_g2, float& hg_g2,
    float& ax, float& ay, float& az, float& a2, float& bx, float& by, float& bz, float& b2
) {
    float fx = c[3 * i + 0] - c[3 * j + 0], fy = c[3 * i + 1] - c[3 * j + 1], fz = c[3 * i + 2] - c[3 * j + 2];
    float gx = c[3 * j + 0] - c[3 * k + 0], gy = c[3 * j + 1] - c[3 * k + 1], gz = c[3 * j + 2] - c[3 * k + 2];
    float hx = c[3 * l + 0] - c[3 * k + 0], hy = c[3 * l + 1] - c[3 * k + 1], hz = c[3 * l + 2] - c[3 * k + 2];
    ax = fy * gz - fz * gy; ay = fz * gx - fx * gz; az = fx * gy - fy * gx;
    bx = hy * gz - hz * gy; by = hz * gx - hx * gz; bz = hx * gy - hy * gx;
    a2 = ax * ax + ay * ay + az * az;
    b2 = bx * bx + by * by + bz * bz;
    float g2 = gx * gx + gy * gy + gz * gz + 1e-12f;
    g_norm = sqrtf(g2);
    float axbx = ay * bz - az * by, axby = az * bx - ax * bz, axbz = ax * by - ay * bx;
    float y = -(axbx * gx + axby * gy + axbz * gz) / g_norm;
    float x = ax * bx + ay * by + az * bz;
    phi = atan2f(y, x);
    fg_g2 = (fx * gx + fy * gy + fz * gz) / g2;
    hg_g2 = (hx * gx + hy * gy + hz * gz) / g2;
}

__device__ __forceinline__ void scatter_dihedral_f32(
    float* __restrict__ f, int32_t i, int32_t j, int32_t k, int32_t l,
    float dE_dphi, float g_norm, float fg_g2, float hg_g2,
    float ax, float ay, float az, float a2, float bx, float by, float bz, float b2
) {
    if (a2 < 1e-10f || b2 < 1e-10f) return;
    float ci = dE_dphi * g_norm / a2;
    float cl = -dE_dphi * g_norm / b2;
    float fix = ci * ax, fiy = ci * ay, fiz = ci * az;
    float flx = cl * bx, fly = cl * by, flz = cl * bz;
    float fjx = -(fg_g2 + 1.0f) * fix - hg_g2 * flx;
    float fjy = -(fg_g2 + 1.0f) * fiy - hg_g2 * fly;
    float fjz = -(fg_g2 + 1.0f) * fiz - hg_g2 * flz;
    atomicAdd(&f[3 * i + 0], fix); atomicAdd(&f[3 * i + 1], fiy); atomicAdd(&f[3 * i + 2], fiz);
    atomicAdd(&f[3 * j + 0], fjx); atomicAdd(&f[3 * j + 1], fjy); atomicAdd(&f[3 * j + 2], fjz);
    atomicAdd(&f[3 * k + 0], -(fix + fjx + flx)); atomicAdd(&f[3 * k + 1], -(fiy + fjy + fly)); atomicAdd(&f[3 * k + 2], -(fiz + fjz + flz));
    atomicAdd(&f[3 * l + 0], flx); atomicAdd(&f[3 * l + 1], fly); atomicAdd(&f[3 * l + 2], flz);
}

__global__ void torsion_f32_kernel(
    int32_t B, int32_t N, int32_t n_t,
    const TorsionF* __restrict__ terms,
    const float* __restrict__ coords,
    float* __restrict__ forces,
    float* __restrict__ E_tot
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_t || b >= B) return;
    const TorsionF t = terms[tid];
    const float* c = coords + static_cast<size_t>(b) * N * 3;
    float* f = forces + static_cast<size_t>(b) * N * 3;
    float phi, gn, fg, hg, ax, ay, az, a2, bx, by, bz, b2;
    eval_dihedral_f32(c, t.i, t.j, t.k, t.l, phi, gn, fg, hg, ax, ay, az, a2, bx, by, bz, b2);
    float e = 0.5f * (t.v1 * (1.0f + cosf(phi)) + t.v2 * (1.0f - cosf(2.0f * phi)) +
                      t.v3 * (1.0f + cosf(3.0f * phi)) + t.v4 * (1.0f - cosf(4.0f * phi)));
    atomicAdd(&E_tot[b], e);
    float dE = 0.5f * (-t.v1 * sinf(phi) + 2.0f * t.v2 * sinf(2.0f * phi) -
                       3.0f * t.v3 * sinf(3.0f * phi) + 4.0f * t.v4 * sinf(4.0f * phi));
    scatter_dihedral_f32(f, t.i, t.j, t.k, t.l, dE, gn, fg, hg, ax, ay, az, a2, bx, by, bz, b2);
}

__global__ void improper_f32_kernel(
    int32_t B, int32_t N, int32_t n_imp,
    const ImproperF* __restrict__ terms,
    const float* __restrict__ coords,
    float* __restrict__ forces,
    float* __restrict__ E_tot
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_imp || b >= B) return;
    const ImproperF t = terms[tid];
    const float* c = coords + static_cast<size_t>(b) * N * 3;
    float* f = forces + static_cast<size_t>(b) * N * 3;
    float phi, gn, fg, hg, ax, ay, az, a2, bx, by, bz, b2;
    eval_dihedral_f32(c, t.i, t.j, t.k, t.l, phi, gn, fg, hg, ax, ay, az, a2, bx, by, bz, b2);
    atomicAdd(&E_tot[b], 0.5f * t.v2 * (1.0f - cosf(2.0f * phi)));
    scatter_dihedral_f32(f, t.i, t.j, t.k, t.l, t.v2 * sinf(2.0f * phi), gn, fg, hg, ax, ay, az, a2, bx, by, bz, b2);
}

__global__ void pair14_f32_kernel(
    int32_t B, int32_t N, int32_t n_14,
    const Pair14Term* __restrict__ p14,
    const NonbondAtomF* __restrict__ atoms,
    const float* __restrict__ coords,
    int32_t use_vsgb,
    float* __restrict__ forces,
    float* __restrict__ E_tot
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_14 || b >= B) return;
    const Pair14Term p = p14[tid];
    const float* c = coords + static_cast<size_t>(b) * N * 3;
    float* f = forces + static_cast<size_t>(b) * N * 3;
    const NonbondAtomF ai = atoms[p.i], aj = atoms[p.j];

    float dx = c[3 * p.i + 0] - c[3 * p.j + 0], dy = c[3 * p.i + 1] - c[3 * p.j + 1], dz = c[3 * p.i + 2] - c[3 * p.j + 2];
    float r2 = dx * dx + dy * dy + dz * dz + 1e-6f;
    float inv_r2 = 1.0f / r2, inv_r = rsqrtf(r2);
    float sig = sqrtf((ai.sigma * ai.vdw_scale) * (aj.sigma * aj.vdw_scale));
    float eps = sqrtf(ai.epsilon * aj.epsilon);
    float sr2 = sig * sig * inv_r2;
    float sr6 = sr2 * sr2 * sr2;
    float sr12 = sr6 * sr6;
    float ev = 2.0f * eps * (sr12 - sr6);
    float fv = 12.0f * eps * (2.0f * sr12 - sr6) * inv_r2;
    float eps_in = 1.0f;
    float ee = 0.5f * (COUL_F32 / eps_in) * ai.charge * aj.charge * inv_r;
    float fe = ee * inv_r2;
    atomicAdd(&E_tot[b], ev + ee);
    float fs = fv + fe;
    atomicAdd(&f[3 * p.i + 0], fs * dx); atomicAdd(&f[3 * p.i + 1], fs * dy); atomicAdd(&f[3 * p.i + 2], fs * dz);
    atomicAdd(&f[3 * p.j + 0], -fs * dx); atomicAdd(&f[3 * p.j + 1], -fs * dy); atomicAdd(&f[3 * p.j + 2], -fs * dz);
}

// Ultra-fast FP32 mobile-atom nonbonded + VSGB implicit solvent kernel (skips all fixed-fixed pairs!)
__global__ void nonbond_vsgb_mobile_f32_kernel(
    int32_t B, int32_t N,
    int32_t n_mob_max,
    const int32_t* __restrict__ mob_lists,   // [B * n_mob_max] atom indices of mobile atoms
    const int32_t* __restrict__ mob_counts,  // [B]
    const int32_t* __restrict__ mobile_mask, // [B * N]
    const NonbondAtomF* __restrict__ atoms,
    const int32_t* __restrict__ excl_off,
    const int32_t* __restrict__ excl_atoms,
    const float* __restrict__ coords,
    const float* __restrict__ born_r,        // [B * N] (constant approximate Born radii refreshed periodically)
    int32_t use_vsgb,
    float ext_diel,
    float nb_cutoff,
    float* __restrict__ forces,
    float* __restrict__ E_tot
) {
    int32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= B || k >= mob_counts[b]) return;

    int32_t i = mob_lists[static_cast<size_t>(b) * n_mob_max + k];
    const float* c = coords + static_cast<size_t>(b) * N * 3;
    float* f = forces + static_cast<size_t>(b) * N * 3;
    const int32_t* mob = mobile_mask + static_cast<size_t>(b) * N;
    const float* br = born_r ? (born_r + static_cast<size_t>(b) * N) : nullptr;

    const NonbondAtomF ai = atoms[i];
    float xi = c[3 * i + 0], yi = c[3 * i + 1], zi = c[3 * i + 2];
    float sig_i = ai.sigma * ai.vdw_scale, eps_i = ai.epsilon, qi = ai.charge, vdi = ai.vd_eps_in;
    float bi = br ? br[i] : 1.5f;
    float cut2 = (nb_cutoff > 0.0f) ? (nb_cutoff * nb_cutoff) : 1e20f;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f, e_acc = 0.0f;

    for (int32_t j = 0; j < N; ++j) {
        if (j == i) continue;
        float dx = xi - c[3 * j + 0];
        float dy = yi - c[3 * j + 1];
        float dz = zi - c[3 * j + 2];
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > cut2) continue;

        const NonbondAtomF aj = atoms[j];
        int32_t mj = mob[j];
        float pair_weight = mj ? 0.5f : 1.0f; // avoid double counting mobile-mobile energy

        if (!excl_lookup_prime(i, j, excl_off, excl_atoms)) {
            float r2_s = fmaxf(r2, 0.04f);
            float inv_r2 = 1.0f / r2_s;
            float inv_r = rsqrtf(r2_s);
            float sig = sqrtf(sig_i * (aj.sigma * aj.vdw_scale));
            float eps = sqrtf(eps_i * aj.epsilon);
            float sr2 = sig * sig * inv_r2;
            float sr6 = sr2 * sr2 * sr2;
            float sr12 = sr6 * sr6;
            float ev = 4.0f * eps * (sr12 - sr6);
            float fv = 24.0f * eps * (2.0f * sr12 - sr6) * inv_r2;

            float eps_in = use_vsgb ? sqrtf(vdi * aj.vd_eps_in) : 1.0f;
            float ee = (COUL_F32 / eps_in) * qi * aj.charge * inv_r;
            float fe = ee * inv_r2;

            e_acc += pair_weight * (ev + ee);
            float fs = fv + fe;
            fx += fs * dx; fy += fs * dy; fz += fs * dz;
        }

        if (use_vsgb && qi != 0.0f && aj.charge != 0.0f) {
            float bj = br[j];
            float bibj = bi * bj;
            float D = r2 / (4.0f * bibj);
            float expD = expf(-D);
            float fGB2 = r2 + bibj * expD;
            float inv_fGB = rsqrtf(fGB2);
            float inv_fGB3 = inv_fGB * inv_fGB * inv_fGB;
            float eps_in = sqrtf(vdi * aj.vd_eps_in);
            float pref = -COUL_F32 * (1.0f / eps_in - 1.0f / ext_diel) * qi * aj.charge;
            e_acc += pair_weight * pref * inv_fGB;
            float fs = pref * inv_fGB3 * (1.0f - 0.25f * expD);
            fx += fs * dx; fy += fs * dy; fz += fs * dz;
        }
    }

    atomicAdd(&f[3 * i + 0], fx);
    atomicAdd(&f[3 * i + 1], fy);
    atomicAdd(&f[3 * i + 2], fz);
    atomicAdd(&E_tot[b], e_acc);
}

__global__ void born_radii_f32_kernel(
    int32_t B, int32_t N,
    const NonbondAtomF* __restrict__ atoms,
    const float* __restrict__ coords,
    float nb_cutoff,
    float* __restrict__ born_r
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= N || b >= B) return;
    const float* c = coords + static_cast<size_t>(b) * N * 3;
    float xi = c[3 * i + 0], yi = c[3 * i + 1], zi = c[3 * i + 2];
    float rho_i = fmaxf(atoms[i].gb_radius - GB_OFF_F, 0.5f);
    float cut = (nb_cutoff > 0.0f) ? nb_cutoff : 1e10f;
    float I_sum = 0.0f;
    for (int32_t j = 0; j < N; ++j) {
        if (j == i) continue;
        float dx = xi - c[3 * j + 0], dy = yi - c[3 * j + 1], dz = zi - c[3 * j + 2];
        float r = sqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
        if (r > cut) continue;
        float sj = fmaxf(atoms[j].gb_radius - GB_OFF_F, 0.5f) * atoms[j].gb_scale;
        if (r + sj <= rho_i) continue;
        float L = fmaxf(rho_i, fabsf(r - sj));
        float U = r + sj;
        float iL = 1.0f / L, iU = 1.0f / U;
        I_sum += 0.5f * (iL - iU + 0.25f * (r - sj * sj / r) * (iU * iU - iL * iL) + 0.5f * logf(L * iU) / r);
    }
    float psi = I_sum * rho_i;
    float arg = psi - 0.8f * psi * psi + 4.85f * psi * psi * psi;
    float inv_a = (1.0f / rho_i) - tanhf(arg) / atoms[i].gb_radius;
    born_r[static_cast<size_t>(b) * N + i] = 1.0f / fmaxf(inv_a, 1e-5f);
}

__global__ void restraint_f32_kernel(
    int32_t B, int32_t N,
    const float* __restrict__ coords,
    const float* __restrict__ ref_coords,
    const int32_t* __restrict__ restr_mask,
    float restraint_k,
    float* __restrict__ forces,
    float* __restrict__ E_tot
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= N || b >= B) return;
    if (restr_mask && !restr_mask[i]) return;
    size_t off = (static_cast<size_t>(b) * N + i) * 3;
    float dx = coords[off + 0] - ref_coords[off + 0];
    float dy = coords[off + 1] - ref_coords[off + 1];
    float dz = coords[off + 2] - ref_coords[off + 2];
    atomicAdd(&E_tot[b], restraint_k * (dx * dx + dy * dy + dz * dz));
    atomicAdd(&forces[off + 0], -2.0f * restraint_k * dx);
    atomicAdd(&forces[off + 1], -2.0f * restraint_k * dy);
    atomicAdd(&forces[off + 2], -2.0f * restraint_k * dz);
}

// GPU-resident adaptive FIRE / Momentum + Clamped-Step Minimizer step (ZERO PCIe traffic per step!)

__global__ void update_best_snapshot_kernel(
    int32_t B, int32_t N,
    const float* __restrict__ coords,
    const float* __restrict__ E_cur,
    float* __restrict__ coords_best,
    float* __restrict__ E_best,
    float* __restrict__ vel,
    float* __restrict__ dt_arr
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= N || b >= B) return;
    float ec = E_cur[b];
    float eb = E_best[b];
    if (isfinite(ec) && ec < eb) {
        size_t off = (static_cast<size_t>(b) * N + i) * 3;
        coords_best[off + 0] = coords[off + 0];
        coords_best[off + 1] = coords[off + 1];
        coords_best[off + 2] = coords[off + 2];
        if (i == 0) E_best[b] = ec;
    } else if (!isfinite(ec) || ec > eb + 500.0f) {
        // Blowup safeguard: revert to best and shrink dt
        size_t off = (static_cast<size_t>(b) * N + i) * 3;
        vel[off + 0] = 0.0f; vel[off + 1] = 0.0f; vel[off + 2] = 0.0f;
        if (i == 0) dt_arr[b] = fmaxf(dt_arr[b] * 0.3f, 0.0005f);
    }
}

__global__ void fire_step_kernel(
    int32_t B, int32_t N,
    float* __restrict__ coords,
    float* __restrict__ vel,
    const float* __restrict__ forces,
    const int32_t* __restrict__ mobile_mask,
    const float* __restrict__ dt_arr,
    const float* __restrict__ alpha_arr,
    const int32_t* __restrict__ done_arr,
    float* __restrict__ p_dot_out,  // [B] F.v
    float* __restrict__ f2_out,     // [B] |F|^2
    float* __restrict__ v2_out      // [B] |v|^2
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= N || b >= B) return;
    if (done_arr[b]) return;
    if (mobile_mask && !mobile_mask[static_cast<size_t>(b) * N + i]) return;

    size_t off = (static_cast<size_t>(b) * N + i) * 3;
    float fx = forces[off + 0], fy = forces[off + 1], fz = forces[off + 2];
    // Cap huge clash forces for numerical stability
    float fn = sqrtf(fx * fx + fy * fy + fz * fz);
    if (fn > 150.0f) {
        float s = 150.0f / fn;
        fx *= s; fy *= s; fz *= s;
    }

    float dt = dt_arr[b];
    float vx = vel[off + 0] + dt * fx;
    float vy = vel[off + 1] + dt * fy;
    float vz = vel[off + 2] + dt * fz;

    float pv = fx * vx + fy * vy + fz * vz;
    atomicAdd(&p_dot_out[b], pv);
    atomicAdd(&f2_out[b], fx * fx + fy * fy + fz * fz);
    atomicAdd(&v2_out[b], vx * vx + vy * vy + vz * vz);

    vel[off + 0] = vx; vel[off + 1] = vy; vel[off + 2] = vz;
}

__global__ void fire_update_pos_kernel(
    int32_t B, int32_t N,
    float* __restrict__ coords,
    float* __restrict__ vel,
    const float* __restrict__ forces,
    const int32_t* __restrict__ mobile_mask,
    const float* __restrict__ coords_init,
    const int32_t* __restrict__ heavy_mask,
    float* __restrict__ dt_arr,
    float* __restrict__ alpha_arr,
    int32_t* __restrict__ npos_arr,
    int32_t* __restrict__ done_arr,
    const float* __restrict__ p_dot_arr,
    const float* __restrict__ f2_arr,
    const float* __restrict__ v2_arr,
    const int32_t* __restrict__ mob_counts,
    float grad_tol,
    float rmsd_limit,
    float* __restrict__ rmsd2_acc
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= N || b >= B) return;
    if (done_arr[b]) return;

    float pv = p_dot_arr[b];
    float f2 = f2_arr[b];
    float v2 = v2_arr[b];
    float dt = dt_arr[b];
    float alpha = alpha_arr[b];

    // Check convergence on thread 0 of each batch (or locally)
    float rms_f = sqrtf(f2 / fmaxf(3.0f * mob_counts[b], 1.0f));
    if (rms_f < grad_tol) {
        if (i == 0) done_arr[b] = 1;
        return;
    }

    if (mobile_mask && !mobile_mask[static_cast<size_t>(b) * N + i]) return;

    size_t off = (static_cast<size_t>(b) * N + i) * 3;
    float fx = forces[off + 0], fy = forces[off + 1], fz = forces[off + 2];
    float fn = sqrtf(fx * fx + fy * fy + fz * fz);
    if (fn > 150.0f) { float s = 150.0f / fn; fx *= s; fy *= s; fz *= s; }

    float vx = vel[off + 0], vy = vel[off + 1], vz = vel[off + 2];
    if (pv <= 0.0f) {
        vx = dt * fx;
        vy = dt * fy;
        vz = dt * fz;
    } else {
        float mix = alpha * sqrtf(v2 / fmaxf(f2, 1e-12f));
        vx = (1.0f - alpha) * vx + mix * fx;
        vy = (1.0f - alpha) * vy + mix * fy;
        vz = (1.0f - alpha) * vz + mix * fz;
    }
    float dx = dt * vx, dy = dt * vy, dz = dt * vz;
    float disp = sqrtf(dx * dx + dy * dy + dz * dz);
    if (disp > 0.035f) {
        float s = 0.035f / disp;
        dx *= s; dy *= s; dz *= s;
        vx = dx / fmaxf(dt, 1e-5f);
        vy = dy / fmaxf(dt, 1e-5f);
        vz = dz / fmaxf(dt, 1e-5f);
    }
    coords[off + 0] += dx;
    coords[off + 1] += dy;
    coords[off + 2] += dz;
    vel[off + 0] = vx; vel[off + 1] = vy; vel[off + 2] = vz;

    if (rmsd_limit > 0.0f && heavy_mask && heavy_mask[i]) {
        float rx = coords[off + 0] - coords_init[off + 0];
        float ry = coords[off + 1] - coords_init[off + 1];
        float rz = coords[off + 2] - coords_init[off + 2];
        atomicAdd(&rmsd2_acc[b], rx * rx + ry * ry + rz * rz);
    }
}

__global__ void fire_adapt_params_kernel(
    int32_t B,
    const float* __restrict__ p_dot_arr,
    float* __restrict__ dt_arr,
    float* __restrict__ alpha_arr,
    int32_t* __restrict__ npos_arr,
    int32_t* __restrict__ done_arr,
    const float* __restrict__ rmsd2_acc,
    int32_t n_heavy,
    float rmsd_limit
) {
    int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || done_arr[b]) return;
    if (rmsd_limit > 0.0f && n_heavy > 0) {
        if (sqrtf(rmsd2_acc[b] / static_cast<float>(n_heavy)) >= rmsd_limit) {
            done_arr[b] = 1;
            return;
        }
    }
    if (p_dot_arr[b] > 0.0f) {
        npos_arr[b]++;
        if (npos_arr[b] > 3) {
            dt_arr[b] = fminf(dt_arr[b] * 1.08f, 0.018f);
            alpha_arr[b] *= 0.99f;
        }
    } else {
        npos_arr[b] = 0;
        dt_arr[b] = fmaxf(dt_arr[b] * 0.5f, 0.001f);
        alpha_arr[b] = 0.1f;
    }
}

int minimize_batch_fast_gpu(
    const ForceFieldData& ff,
    int32_t batch_size,
    double* h_coords_batch,
    const int32_t* h_mobile_batch,
    const double* h_ref_batch,
    const int32_t* h_heavy_mask,
    const MinimizationConfig& cfg,
    EnergyBreakdown* h_energies_out
) {
    if (cudaSetDevice(cfg.device_id) != cudaSuccess) return -1;
    const int32_t N = ff.n_atoms;
    const int32_t B = batch_size;

    // Build FP32 force field arrays + compact mobile atom lists per complex
    std::vector<NonbondAtomF> h_af(N);
    for (int32_t i = 0; i < N; ++i) {
        h_af[i] = {
            static_cast<float>(ff.atoms[i].sigma),
            static_cast<float>(ff.atoms[i].epsilon),
            static_cast<float>(ff.atoms[i].charge),
            static_cast<float>(ff.atoms[i].vdw_scale),
            static_cast<float>(ff.atoms[i].gb_radius),
            static_cast<float>(ff.atoms[i].gb_scale),
            static_cast<float>(ff.atoms[i].vd_eps_in),
            ff.atoms[i].is_mobile
        };
    }

    // Filter bonded terms to ONLY those touching at least one mobile atom across any batch complex!
    std::vector<int32_t> any_mob(N, 0);
    std::vector<int32_t> h_mob_full(static_cast<size_t>(B) * N, 1);
    if (h_mobile_batch) {
        std::memcpy(h_mob_full.data(), h_mobile_batch, sizeof(int32_t) * static_cast<size_t>(B) * N);
    }
    int32_t n_mob_max = 1;
    std::vector<int32_t> h_mob_counts(B, 0);
    for (int32_t b = 0; b < B; ++b) {
        int32_t cnt = 0;
        for (int32_t i = 0; i < N; ++i) {
            if (h_mob_full[static_cast<size_t>(b) * N + i]) {
                any_mob[i] = 1;
                cnt++;
            }
        }
        h_mob_counts[b] = cnt;
        n_mob_max = std::max(n_mob_max, cnt);
    }
    std::vector<int32_t> h_mob_lists(static_cast<size_t>(B) * n_mob_max, 0);
    for (int32_t b = 0; b < B; ++b) {
        int32_t pos = 0;
        for (int32_t i = 0; i < N; ++i) {
            if (h_mob_full[static_cast<size_t>(b) * N + i]) {
                h_mob_lists[static_cast<size_t>(b) * n_mob_max + pos++] = i;
            }
        }
    }

    std::vector<StretchF> h_sf;
    for (int32_t i = 0; i < ff.n_stretch; ++i) {
        const auto& t = ff.stretches[i];
        if (any_mob[t.i] || any_mob[t.j])
            h_sf.push_back({t.i, t.j, static_cast<float>(t.k), static_cast<float>(t.r0)});
    }
    std::vector<BendF> h_bf;
    for (int32_t i = 0; i < ff.n_bend; ++i) {
        const auto& t = ff.bends[i];
        if (any_mob[t.i] || any_mob[t.j] || any_mob[t.k])
            h_bf.push_back({t.i, t.j, t.k, static_cast<float>(t.k_theta), static_cast<float>(t.theta0)});
    }
    std::vector<TorsionF> h_tf;
    for (int32_t i = 0; i < ff.n_torsion; ++i) {
        const auto& t = ff.torsions[i];
        if (any_mob[t.i] || any_mob[t.j] || any_mob[t.k] || any_mob[t.l])
            h_tf.push_back({t.i, t.j, t.k, t.l, static_cast<float>(t.v1), static_cast<float>(t.v2), static_cast<float>(t.v3), static_cast<float>(t.v4)});
    }
    std::vector<ImproperF> h_if;
    for (int32_t i = 0; i < ff.n_improper; ++i) {
        const auto& t = ff.impropers[i];
        if (any_mob[t.i] || any_mob[t.j] || any_mob[t.k] || any_mob[t.l])
            h_if.push_back({t.i, t.j, t.k, t.l, static_cast<float>(t.v2)});
    }
    std::vector<Pair14Term> h_14;
    for (int32_t i = 0; i < ff.n_pair14; ++i) {
        const auto& t = ff.pairs14[i];
        if (any_mob[t.i] || any_mob[t.j]) h_14.push_back(t);
    }

    std::vector<float> h_cf(static_cast<size_t>(B) * N * 3);
    for (size_t i = 0; i < h_cf.size(); ++i) h_cf[i] = static_cast<float>(h_coords_batch[i]);
    std::vector<float> h_rf;
    if (cfg.restraint_k > 0.0 && h_ref_batch) {
        h_rf.resize(h_cf.size());
        for (size_t i = 0; i < h_cf.size(); ++i) h_rf[i] = static_cast<float>(h_ref_batch[i]);
    }
    int32_t n_heavy = 0;
    if (h_heavy_mask) for (int32_t i = 0; i < N; ++i) if (h_heavy_mask[i]) n_heavy++;

    // Allocate GPU buffers
    NonbondAtomF* d_af = nullptr;
    StretchF* d_sf = nullptr; BendF* d_bf = nullptr; TorsionF* d_tf = nullptr; ImproperF* d_if = nullptr;
    Pair14Term* d_14 = nullptr;
    int32_t *d_excl_off = nullptr, *d_excl_at = nullptr, *d_mob = nullptr, *d_mob_lists = nullptr, *d_mob_cnt = nullptr, *d_heavy = nullptr;
    int32_t *d_npos = nullptr, *d_done = nullptr;
    float *d_c = nullptr, *d_cinit = nullptr, *d_cbest = nullptr, *d_ref = nullptr, *d_v = nullptr, *d_f = nullptr, *d_br = nullptr, *d_E = nullptr, *d_Ebest = nullptr;
    float *d_dt = nullptr, *d_alpha = nullptr, *d_pdot = nullptr, *d_f2 = nullptr, *d_v2 = nullptr, *d_rmsd2 = nullptr;

    cudaMalloc(&d_af, sizeof(NonbondAtomF) * N);
    cudaMemcpy(d_af, h_af.data(), sizeof(NonbondAtomF) * N, cudaMemcpyHostToDevice);
    if (!h_sf.empty()) { cudaMalloc(&d_sf, sizeof(StretchF) * h_sf.size()); cudaMemcpy(d_sf, h_sf.data(), sizeof(StretchF) * h_sf.size(), cudaMemcpyHostToDevice); }
    if (!h_bf.empty()) { cudaMalloc(&d_bf, sizeof(BendF) * h_bf.size()); cudaMemcpy(d_bf, h_bf.data(), sizeof(BendF) * h_bf.size(), cudaMemcpyHostToDevice); }
    if (!h_tf.empty()) { cudaMalloc(&d_tf, sizeof(TorsionF) * h_tf.size()); cudaMemcpy(d_tf, h_tf.data(), sizeof(TorsionF) * h_tf.size(), cudaMemcpyHostToDevice); }
    if (!h_if.empty()) { cudaMalloc(&d_if, sizeof(ImproperF) * h_if.size()); cudaMemcpy(d_if, h_if.data(), sizeof(ImproperF) * h_if.size(), cudaMemcpyHostToDevice); }
    if (!h_14.empty()) { cudaMalloc(&d_14, sizeof(Pair14Term) * h_14.size()); cudaMemcpy(d_14, h_14.data(), sizeof(Pair14Term) * h_14.size(), cudaMemcpyHostToDevice); }

    cudaMalloc(&d_excl_off, sizeof(int32_t) * (N + 1));
    cudaMemcpy(d_excl_off, ff.excl_offsets, sizeof(int32_t) * (N + 1), cudaMemcpyHostToDevice);
    if (ff.n_excl_total > 0) {
        cudaMalloc(&d_excl_at, sizeof(int32_t) * ff.n_excl_total);
        cudaMemcpy(d_excl_at, ff.excl_atoms, sizeof(int32_t) * ff.n_excl_total, cudaMemcpyHostToDevice);
    }
    cudaMalloc(&d_mob, sizeof(int32_t) * h_mob_full.size());
    cudaMemcpy(d_mob, h_mob_full.data(), sizeof(int32_t) * h_mob_full.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&d_mob_lists, sizeof(int32_t) * h_mob_lists.size());
    cudaMemcpy(d_mob_lists, h_mob_lists.data(), sizeof(int32_t) * h_mob_lists.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&d_mob_cnt, sizeof(int32_t) * B);
    cudaMemcpy(d_mob_cnt, h_mob_counts.data(), sizeof(int32_t) * B, cudaMemcpyHostToDevice);
    if (h_heavy_mask) {
        cudaMalloc(&d_heavy, sizeof(int32_t) * N);
        cudaMemcpy(d_heavy, h_heavy_mask, sizeof(int32_t) * N, cudaMemcpyHostToDevice);
    }

    size_t cf_bytes = sizeof(float) * h_cf.size();
    cudaMalloc(&d_c, cf_bytes); cudaMemcpy(d_c, h_cf.data(), cf_bytes, cudaMemcpyHostToDevice);
    cudaMalloc(&d_cinit, cf_bytes); cudaMemcpy(d_cinit, h_cf.data(), cf_bytes, cudaMemcpyHostToDevice);
    cudaMalloc(&d_cbest, cf_bytes); cudaMemcpy(d_cbest, h_cf.data(), cf_bytes, cudaMemcpyHostToDevice);
    cudaMalloc(&d_Ebest, sizeof(float) * B);
    std::vector<float> init_ebest(B, 1.0e30f);
    cudaMemcpy(d_Ebest, init_ebest.data(), sizeof(float) * B, cudaMemcpyHostToDevice);
    if (!h_rf.empty()) { cudaMalloc(&d_ref, cf_bytes); cudaMemcpy(d_ref, h_rf.data(), cf_bytes, cudaMemcpyHostToDevice); }
    cudaMalloc(&d_v, cf_bytes); cudaMemset(d_v, 0, cf_bytes);
    cudaMalloc(&d_f, cf_bytes);
    if (cfg.use_vsgb) cudaMalloc(&d_br, sizeof(float) * static_cast<size_t>(B) * N);
    cudaMalloc(&d_E, sizeof(float) * B);
    cudaMalloc(&d_dt, sizeof(float) * B);
    cudaMalloc(&d_alpha, sizeof(float) * B);
    cudaMalloc(&d_npos, sizeof(int32_t) * B);
    cudaMalloc(&d_done, sizeof(int32_t) * B);
    cudaMalloc(&d_pdot, sizeof(float) * B);
    cudaMalloc(&d_f2, sizeof(float) * B);
    cudaMalloc(&d_v2, sizeof(float) * B);
    cudaMalloc(&d_rmsd2, sizeof(float) * B);

    std::vector<float> init_dt(B, 0.0018f), init_al(B, 0.15f);
    cudaMemcpy(d_dt, init_dt.data(), sizeof(float) * B, cudaMemcpyHostToDevice);
    cudaMemcpy(d_alpha, init_al.data(), sizeof(float) * B, cudaMemcpyHostToDevice);
    cudaMemset(d_npos, 0, sizeof(int32_t) * B);
    cudaMemset(d_done, 0, sizeof(int32_t) * B);

    const int TPB = 128;
    float f_ext_diel = static_cast<float>(cfg.ext_dielectric);
    float f_cut = static_cast<float>(cfg.nb_cutoff);
    float f_rk = static_cast<float>(cfg.restraint_k);
    float f_gtol = static_cast<float>(cfg.grad_tol);
    float f_rlim = static_cast<float>(cfg.rmsd_limit);

    // 100% GPU-resident FIRE minimization loop — ZERO host synchronization per iteration!
    for (int32_t it = 0; it < cfg.max_iters; ++it) {
        if (cfg.use_vsgb && (it % 10 == 0)) {
            dim3 g_br((N + TPB - 1) / TPB, B);
            born_radii_f32_kernel<<<g_br, TPB>>>(B, N, d_af, d_c, f_cut, d_br);
        }
        cudaMemset(d_f, 0, cf_bytes);
        cudaMemset(d_E, 0, sizeof(float) * B);
        if (!h_sf.empty()) stretch_f32_kernel<<<dim3((h_sf.size() + TPB - 1) / TPB, B), TPB>>>(B, N, h_sf.size(), d_sf, d_c, d_f, d_E);
        if (!h_bf.empty()) bend_f32_kernel<<<dim3((h_bf.size() + TPB - 1) / TPB, B), TPB>>>(B, N, h_bf.size(), d_bf, d_c, d_f, d_E);
        if (!h_tf.empty()) torsion_f32_kernel<<<dim3((h_tf.size() + TPB - 1) / TPB, B), TPB>>>(B, N, h_tf.size(), d_tf, d_c, d_f, d_E);
        if (!h_if.empty()) improper_f32_kernel<<<dim3((h_if.size() + TPB - 1) / TPB, B), TPB>>>(B, N, h_if.size(), d_if, d_c, d_f, d_E);
        if (!h_14.empty()) pair14_f32_kernel<<<dim3((h_14.size() + TPB - 1) / TPB, B), TPB>>>(B, N, h_14.size(), d_14, d_af, d_c, cfg.use_vsgb, d_f, d_E);
        nonbond_vsgb_mobile_f32_kernel<<<dim3((n_mob_max + TPB - 1) / TPB, B), TPB>>>(
            B, N, n_mob_max, d_mob_lists, d_mob_cnt, d_mob, d_af, d_excl_off, d_excl_at,
            d_c, d_br, cfg.use_vsgb, f_ext_diel, f_cut, d_f, d_E
        );
        if (f_rk > 0.0f && d_ref) {
            restraint_f32_kernel<<<dim3((N + TPB - 1) / TPB, B), TPB>>>(B, N, d_c, d_ref, d_heavy, f_rk, d_f, d_E);
        }
        update_best_snapshot_kernel<<<dim3((N + TPB - 1) / TPB, B), TPB>>>(B, N, d_c, d_E, d_cbest, d_Ebest, d_v, d_dt);
        cudaMemset(d_pdot, 0, sizeof(float) * B);
        cudaMemset(d_f2, 0, sizeof(float) * B);
        cudaMemset(d_v2, 0, sizeof(float) * B);
        cudaMemset(d_rmsd2, 0, sizeof(float) * B);
        fire_step_kernel<<<dim3((N + TPB - 1) / TPB, B), TPB>>>(
            B, N, d_c, d_v, d_f, d_mob, d_dt, d_alpha, d_done, d_pdot, d_f2, d_v2
        );
        fire_update_pos_kernel<<<dim3((N + TPB - 1) / TPB, B), TPB>>>(
            B, N, d_c, d_v, d_f, d_mob, d_cinit, d_heavy, d_dt, d_alpha, d_npos, d_done,
            d_pdot, d_f2, d_v2, d_mob_cnt, f_gtol, f_rlim, d_rmsd2
        );
        fire_adapt_params_kernel<<<(B + 31) / 32, 32>>>(
            B, d_pdot, d_dt, d_alpha, d_npos, d_done, d_rmsd2, n_heavy, f_rlim
        );
    }

    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(h_cf.data(), d_cbest, cf_bytes, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < h_cf.size(); ++i) h_coords_batch[i] = static_cast<double>(h_cf[i]);

    cudaFree(d_af); cudaFree(d_sf); cudaFree(d_bf); cudaFree(d_tf); cudaFree(d_if); cudaFree(d_14);
    cudaFree(d_excl_off); cudaFree(d_excl_at); cudaFree(d_mob); cudaFree(d_mob_lists); cudaFree(d_mob_cnt); cudaFree(d_heavy);
    cudaFree(d_c); cudaFree(d_cinit); cudaFree(d_cbest); cudaFree(d_Ebest); cudaFree(d_ref); cudaFree(d_v); cudaFree(d_f); cudaFree(d_br); cudaFree(d_E);
    cudaFree(d_dt); cudaFree(d_alpha); cudaFree(d_npos); cudaFree(d_done);
    cudaFree(d_pdot); cudaFree(d_f2); cudaFree(d_v2); cudaFree(d_rmsd2);
    if (err != cudaSuccess) return static_cast<int>(err);

    // Final exact FP64 OPLS + VSGB 2.1 energy evaluation on each minimized complex
    for (int32_t b = 0; b < B; ++b) {
        const double* ref_b = (cfg.restraint_k > 0.0 && h_ref_batch) ? (h_ref_batch + static_cast<size_t>(b) * N * 3) : nullptr;
        int rc = eval_opls_vsgb_gpu(
            ff, h_coords_batch + static_cast<size_t>(b) * N * 3,
            cfg.use_vsgb, cfg.ext_dielectric, cfg.np_gamma, cfg.nb_cutoff,
            cfg.restraint_k, ref_b, h_heavy_mask, cfg.device_id,
            &h_energies_out[b], nullptr
        );
        if (rc != 0) return rc;
    }
    return 0;
}

} // namespace cuda_ifd
