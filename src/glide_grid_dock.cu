#include "cuda_ifd/glide_grid_dock.cuh"
#include "cuda_ifd/types.h"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>

namespace cuda_ifd {

constexpr float COUL_F = 332.063762f;
constexpr int MAX_LIG_ATOMS = 192;
constexpr int MAX_ROT_BONDS = 32;
constexpr int MAX_SITE_POINTS = 96;

__global__ void build_receptor_grids_kernel(
    int32_t batch_size,
    int32_t n_rec_atoms,
    const ReceptorGridAtom* __restrict__ rec_atoms_batch,
    const GridSpec* __restrict__ specs,
    float* __restrict__ grids_out
) {
    int32_t b = blockIdx.y;
    if (b >= batch_size) return;

    const GridSpec sp = specs[b];
    int32_t n_vox = sp.nx * sp.ny * sp.nz;
    int32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n_vox) return;

    int32_t iz = v % sp.nz;
    int32_t tmp = v / sp.nz;
    int32_t iy = tmp % sp.ny;
    int32_t ix = tmp / sp.ny;

    float gx = sp.origin_x + ix * sp.spacing;
    float gy = sp.origin_y + iy * sp.spacing;
    float gz = sp.origin_z + iz * sp.spacing;

    const ReceptorGridAtom* rec = rec_atoms_batch + static_cast<size_t>(b) * n_rec_atoms;
    float g_vdwA = 0.0f, g_vdwB = 0.0f, g_elec = 0.0f;
    float g_hbd = 0.0f, g_hba = 0.0f, g_lipo = 0.0f;

    constexpr float CUT2 = 144.0f;
    const float rsoft2 = (sp.recep_vscale < 0.8f) ? 0.49f : 0.25f;

    for (int32_t j = 0; j < n_rec_atoms; ++j) {
        const ReceptorGridAtom a = rec[j];
        float dx = gx - a.x;
        float dy = gy - a.y;
        float dz = gz - a.z;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > CUT2) continue;

        float vscale = 1.0f;
        if (sp.use_per_atom_scale) {
            vscale = a.atom_vscale;
        } else if (fabsf(a.charge) <= sp.recep_ccut || sp.recep_ccut < 0.0f) {
            vscale = sp.recep_vscale;
        }
        float sig_j = a.sigma * vscale;
        float eps_j = a.epsilon;

        float r2_s = r2 + rsoft2;
        float inv_r2 = 1.0f / r2_s;
        float inv_r6 = inv_r2 * inv_r2 * inv_r2;
        float inv_r12 = inv_r6 * inv_r6;

        float two_sqrt_eps = 2.0f * sqrtf(fmaxf(eps_j, 0.0f));
        float sig3 = sig_j * sig_j * sig_j;
        float sig6 = sig3 * sig3;

        g_vdwA += fminf(two_sqrt_eps * sig6 * inv_r12, 2.0e5f);
        g_vdwB += fminf(two_sqrt_eps * sig3 * inv_r6,  1.0e4f);

        float r = sqrtf(fmaxf(r2, 0.36f));
        float eps_r = fmaxf(4.0f * r, 4.0f);
        g_elec += (COUL_F * a.charge) / (eps_r * r);

        if (a.hbond_role == 1 || a.hbond_role == 3) {
            if (r > 1.3f && r < 3.3f) {
                float d = (r - 1.95f) / 0.50f;
                float radial = expf(-0.5f * d * d);
                float cos_ang = (dx * a.hx + dy * a.hy + dz * a.hz) / r;
                g_hbd += -1.0f * radial * (0.35f + 0.65f * fmaxf(0.0f, cos_ang));
            }
        }
        if (a.hbond_role == 2 || a.hbond_role == 3) {
            if (r > 1.3f && r < 3.3f) {
                float d = (r - 1.95f) / 0.50f;
                g_hba += -1.0f * expf(-0.5f * d * d);
            }
        }
        if (a.hbond_role == 4) {
            if (r > 1.5f && r < 3.2f) {
                float d = (r - 2.15f) / 0.45f;
                g_hbd += -2.5f * expf(-0.5f * d * d);
            }
        }
        if (a.lipo_weight > 0.0f && r < 5.5f) {
            float w = (r <= 3.8f) ? 1.0f : (5.5f - r) / 1.7f;
            g_lipo += -a.lipo_weight * w;
        }
    }

    size_t base = static_cast<size_t>(b) * 6 * n_vox;
    grids_out[base + 0 * n_vox + v] = g_vdwA;
    grids_out[base + 1 * n_vox + v] = g_vdwB;
    grids_out[base + 2 * n_vox + v] = g_elec;
    grids_out[base + 3 * n_vox + v] = g_hbd;
    grids_out[base + 4 * n_vox + v] = g_hba;
    grids_out[base + 5 * n_vox + v] = g_lipo;
}

__device__ __forceinline__ float trilinear_val_grad(
    const float* __restrict__ grid,
    int32_t nx, int32_t ny, int32_t nz,
    float fx, float fy, float fz,
    float inv_spacing,
    float& gx, float& gy, float& gz
) {
    if (fx < 0.0f || fy < 0.0f || fz < 0.0f ||
        fx >= (nx - 1.001f) || fy >= (ny - 1.001f) || fz >= (nz - 1.001f)) {
        float pen = 0.0f;
        gx = gy = gz = 0.0f;
        if (fx < 0.0f) { pen += 80.0f * fx * fx; gx = 160.0f * fx * inv_spacing; }
        else if (fx > nx - 1.0f) { float d = fx - (nx - 1.0f); pen += 80.0f * d * d; gx = 160.0f * d * inv_spacing; }
        if (fy < 0.0f) { pen += 80.0f * fy * fy; gy = 160.0f * fy * inv_spacing; }
        else if (fy > ny - 1.0f) { float d = fy - (ny - 1.0f); pen += 80.0f * d * d; gy = 160.0f * d * inv_spacing; }
        if (fz < 0.0f) { pen += 80.0f * fz * fz; gz = 160.0f * fz * inv_spacing; }
        else if (fz > nz - 1.0f) { float d = fz - (nz - 1.0f); pen += 80.0f * d * d; gz = 160.0f * d * inv_spacing; }
        return 800.0f + pen;
    }

    int32_t x0 = static_cast<int32_t>(fx);
    int32_t y0 = static_cast<int32_t>(fy);
    int32_t z0 = static_cast<int32_t>(fz);
    float tx = fx - x0, ty = fy - y0, tz = fz - z0;
    float mx = 1.0f - tx, my = 1.0f - ty, mz = 1.0f - tz;

    int32_t s_y = nz, s_x = ny * nz;
    int32_t idx = x0 * s_x + y0 * s_y + z0;

    float c000 = grid[idx], c001 = grid[idx + 1];
    float c010 = grid[idx + s_y], c011 = grid[idx + s_y + 1];
    float c100 = grid[idx + s_x], c101 = grid[idx + s_x + 1];
    float c110 = grid[idx + s_x + s_y], c111 = grid[idx + s_x + s_y + 1];

    float c00 = c000 * mz + c001 * tz;
    float c01 = c010 * mz + c011 * tz;
    float c10 = c100 * mz + c101 * tz;
    float c11 = c110 * mz + c111 * tz;
    float c0 = c00 * my + c01 * ty;
    float c1 = c10 * my + c11 * ty;
    float val = c0 * mx + c1 * tx;

    gx = (c1 - c0) * inv_spacing;
    gy = ((c01 - c00) * mx + (c11 - c10) * tx) * inv_spacing;
    gz = (((c001 - c000) * my + (c011 - c010) * ty) * mx +
          ((c101 - c100) * my + (c111 - c110) * ty) * tx) * inv_spacing;
    return val;
}

__device__ __forceinline__ uint32_t lcg_next(uint32_t& s) {
    s = 1664525u * s + 1013904223u;
    return s;
}
__device__ __forceinline__ float rand_u01(uint32_t& s) {
    return (lcg_next(s) >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void rodrigues_rotate(
    float& x, float& y, float& z,
    float px, float py, float pz,
    float ux, float uy, float uz,
    float angle
) {
    float vx = x - px, vy = y - py, vz = z - pz;
    float ca = cosf(angle), sa = sinf(angle);
    float dot = ux * vx + uy * vy + uz * vz;
    float cx = uy * vz - uz * vy;
    float cy = uz * vx - ux * vz;
    float cz = ux * vy - uy * vx;
    x = px + vx * ca + cx * sa + ux * dot * (1.0f - ca);
    y = py + vy * ca + cy * sa + uy * dot * (1.0f - ca);
    z = pz + vz * ca + cz * sa + uz * dot * (1.0f - ca);
}

__device__ __forceinline__ void apply_pose_dof(
    int32_t n_lig,
    const LigandDockAtom* __restrict__ lig,
    int32_t n_rot,
    const RotatableBond* __restrict__ rot_bonds,
    const int32_t* __restrict__ rot_lists,
    float tx, float ty, float tz,
    float rx, float ry, float rz,
    const float* chis,
    float* cx, float* cy, float* cz
) {
    for (int32_t i = 0; i < n_lig; ++i) {
        cx[i] = lig[i].x0; cy[i] = lig[i].y0; cz[i] = lig[i].z0;
    }
    for (int32_t t = 0; t < n_rot; ++t) {
        float ang = chis[t];
        if (fabsf(ang) < 1e-6f) continue;
        const RotatableBond rb = rot_bonds[t];
        float px = cx[rb.atom_a], py = cy[rb.atom_a], pz = cz[rb.atom_a];
        float ux = cx[rb.atom_b] - px, uy = cy[rb.atom_b] - py, uz = cz[rb.atom_b] - pz;
        float ulen = sqrtf(ux * ux + uy * uy + uz * uz);
        if (ulen < 1e-6f) continue;
        ux /= ulen; uy /= ulen; uz /= ulen;
        for (int32_t k = 0; k < rb.mask_len; ++k) {
            int32_t ai = rot_lists[rb.mask_offset + k];
            rodrigues_rotate(cx[ai], cy[ai], cz[ai], px, py, pz, ux, uy, uz, ang);
        }
    }
    float ang = sqrtf(rx * rx + ry * ry + rz * rz);
    float ux = 0.0f, uy = 0.0f, uz = 1.0f;
    if (ang > 1e-6f) { ux = rx / ang; uy = ry / ang; uz = rz / ang; }
    for (int32_t i = 0; i < n_lig; ++i) {
        if (ang > 1e-6f) {
            rodrigues_rotate(cx[i], cy[i], cz[i], 0.0f, 0.0f, 0.0f, ux, uy, uz, ang);
        }
        cx[i] += tx; cy[i] += ty; cz[i] += tz;
    }
}

__device__ __forceinline__ bool lig_is_excluded(
    int32_t i, int32_t j,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ atoms
) {
    int32_t lo_a = (i < j) ? i : j, hi_a = (i < j) ? j : i;
    int32_t lo = offsets[lo_a], hi = offsets[lo_a + 1] - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t val = atoms[mid];
        if (val == hi_a) return true;
        if (val < hi_a) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

__device__ float eval_pose_grid_energy_grad(
    const GridSpec& sp,
    const DockConfig& cfg,
    const float* __restrict__ grid_base,
    int32_t n_lig,
    const LigandDockAtom* __restrict__ lig,
    const int32_t* __restrict__ lig_excl_off,
    const int32_t* __restrict__ lig_excl_atoms,
    const float* cx, const float* cy, const float* cz,
    float* gx_out, float* gy_out, float* gz_out,
    bool compute_grad
) {
    int32_t n_vox = sp.nx * sp.ny * sp.nz;
    float inv_sp = 1.0f / sp.spacing;
    const float* gA = grid_base + 0 * n_vox;
    const float* gB = grid_base + 1 * n_vox;
    const float* gE = grid_base + 2 * n_vox;
    const float* gD = grid_base + 3 * n_vox;
    const float* gH = grid_base + 4 * n_vox;
    const float* gL = grid_base + 5 * n_vox;

    float e_vdw = 0.0f, e_coul = 0.0f, e_hb = 0.0f, e_lipo = 0.0f, e_int = 0.0f, e_box = 0.0f;
    float com_x = 0.0f, com_y = 0.0f, com_z = 0.0f;

    for (int32_t i = 0; i < n_lig; ++i) {
        com_x += cx[i]; com_y += cy[i]; com_z += cz[i];
        const LigandDockAtom a = lig[i];
        float fx = (cx[i] - sp.origin_x) * inv_sp;
        float fy = (cy[i] - sp.origin_y) * inv_sp;
        float fz = (cz[i] - sp.origin_z) * inv_sp;

        float vsc = (fabsf(a.charge) <= cfg.lig_ccut || cfg.lig_ccut < 0.0f) ? cfg.lig_vscale : 1.0f;
        float sig = a.sigma * vsc;
        float sig3 = sig * sig * sig;
        float sig6 = sig3 * sig3;
        float two_sqrt_eps = 2.0f * sqrtf(fmaxf(a.epsilon, 0.0f));
        float coeffA = two_sqrt_eps * sig6;
        float coeffB = two_sqrt_eps * sig3;

        float dAx, dAy, dAz, dBx, dBy, dBz, dEx, dEy, dEz;
        float vA = trilinear_val_grad(gA, sp.nx, sp.ny, sp.nz, fx, fy, fz, inv_sp, dAx, dAy, dAz);
        float vB = trilinear_val_grad(gB, sp.nx, sp.ny, sp.nz, fx, fy, fz, inv_sp, dBx, dBy, dBz);
        float vE = trilinear_val_grad(gE, sp.nx, sp.ny, sp.nz, fx, fy, fz, inv_sp, dEx, dEy, dEz);

        float raw_vdw = coeffA * vA - coeffB * vB;
        float cap_scale = 1.0f;
        if (raw_vdw > 60.0f) {
            e_vdw += 60.0f + 15.0f * logf(1.0f + (raw_vdw - 60.0f) / 15.0f);
            cap_scale = 1.0f / (1.0f + (raw_vdw - 60.0f) / 15.0f);
        } else {
            e_vdw += raw_vdw;
        }
        e_coul += a.charge * vE;

        float gradx = 0.8f * cap_scale * (coeffA * dAx - coeffB * dBx) + 0.8f * a.charge * dEx;
        float grady = 0.8f * cap_scale * (coeffA * dAy - coeffB * dBy) + 0.8f * a.charge * dEy;
        float gradz = 0.8f * cap_scale * (coeffA * dAz - coeffB * dBz) + 0.8f * a.charge * dEz;

        if (a.hbond_role == 2 || a.hbond_role == 3) {
            float dDx, dDy, dDz;
            float vD = trilinear_val_grad(gD, sp.nx, sp.ny, sp.nz, fx, fy, fz, inv_sp, dDx, dDy, dDz);
            e_hb += 1.5f * vD;
            gradx += 1.5f * dDx; grady += 1.5f * dDy; gradz += 1.5f * dDz;
        }
        if (a.hbond_role == 1 || a.hbond_role == 3) {
            float dHx, dHy, dHz;
            float vH = trilinear_val_grad(gH, sp.nx, sp.ny, sp.nz, fx, fy, fz, inv_sp, dHx, dHy, dHz);
            e_hb += 1.5f * vH;
            gradx += 1.5f * dHx; grady += 1.5f * dHy; gradz += 1.5f * dHz;
        }
        if (a.lipo_weight > 0.0f) {
            float dLx, dLy, dLz;
            float vL = trilinear_val_grad(gL, sp.nx, sp.ny, sp.nz, fx, fy, fz, inv_sp, dLx, dLy, dLz);
            float lw = 0.045f * a.lipo_weight;
            e_lipo += lw * vL;
            gradx += lw * dLx; grady += lw * dLy; gradz += lw * dLz;
        }
        if (compute_grad) {
            gx_out[i] = gradx; gy_out[i] = grady; gz_out[i] = gradz;
        }
    }

    com_x /= n_lig; com_y /= n_lig; com_z /= n_lig;
    float bx_g = 0.0f, by_g = 0.0f, bz_g = 0.0f;
    float dx_b = fabsf(com_x - cfg.inner_cx) - cfg.inner_half_x;
    float dy_b = fabsf(com_y - cfg.inner_cy) - cfg.inner_half_y;
    float dz_b = fabsf(com_z - cfg.inner_cz) - cfg.inner_half_z;
    if (dx_b > 0.0f) { e_box += 40.0f * dx_b * dx_b; bx_g = 80.0f * dx_b * ((com_x > cfg.inner_cx) ? 1.0f : -1.0f) / n_lig; }
    if (dy_b > 0.0f) { e_box += 40.0f * dy_b * dy_b; by_g = 80.0f * dy_b * ((com_y > cfg.inner_cy) ? 1.0f : -1.0f) / n_lig; }
    if (dz_b > 0.0f) { e_box += 40.0f * dz_b * dz_b; bz_g = 80.0f * dz_b * ((com_z > cfg.inner_cz) ? 1.0f : -1.0f) / n_lig; }
    if (compute_grad && e_box > 0.0f) {
        for (int32_t i = 0; i < n_lig; ++i) {
            gx_out[i] += bx_g; gy_out[i] += by_g; gz_out[i] += bz_g;
        }
    }

    for (int32_t i = 0; i < n_lig; ++i) {
        for (int32_t j = i + 1; j < n_lig; ++j) {
            if (lig_is_excluded(i, j, lig_excl_off, lig_excl_atoms)) continue;
            float dx = cx[i] - cx[j], dy = cy[i] - cy[j], dz = cz[i] - cz[j];
            float r2 = dx * dx + dy * dy + dz * dz + 0.16f;
            float sig = sqrtf(lig[i].sigma * lig[j].sigma) * 0.85f;
            if (r2 > sig * sig * 4.0f) continue;
            float eps = sqrtf(fmaxf(lig[i].epsilon * lig[j].epsilon, 0.0f));
            float sr2 = (sig * sig) / r2;
            float sr6 = sr2 * sr2 * sr2;
            float ev = 4.0f * eps * (sr6 * sr6 - sr6);
            if (ev > 0.0f) {
                e_int += 0.3f * ev;
                if (compute_grad) {
                    float fsc = -0.3f * 24.0f * eps * (2.0f * sr6 * sr6 - sr6) / r2;
                    gx_out[i] += fsc * dx; gy_out[i] += fsc * dy; gz_out[i] += fsc * dz;
                    gx_out[j] -= fsc * dx; gy_out[j] -= fsc * dy; gz_out[j] -= fsc * dz;
                }
            }
        }
    }
    return 0.8f * e_vdw + 0.8f * e_coul + e_hb + e_lipo + e_int + e_box;
}

__global__ void rough_dock_search_kernel(
    int32_t batch_size,
    int32_t n_init_poses,
    const GridSpec* __restrict__ specs,
    const float* __restrict__ grids,
    const float* __restrict__ site_pts,
    const int32_t* __restrict__ n_site_pts,
    int32_t n_lig,
    const LigandDockAtom* __restrict__ lig,
    int32_t n_rot,
    const RotatableBond* __restrict__ rot_bonds,
    const int32_t* __restrict__ rot_lists,
    const int32_t* __restrict__ lig_excl_off,
    const int32_t* __restrict__ lig_excl_atoms,
    const DockConfig* __restrict__ cfgs,
    float* __restrict__ dofs_out,
    float* __restrict__ scores_out
) {
    int32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= batch_size || p >= n_init_poses) return;

    const GridSpec sp = specs[b];
    const DockConfig cfg = cfgs[b];
    int32_t n_vox = sp.nx * sp.ny * sp.nz;
    const float* grid_base = grids + static_cast<size_t>(b) * 6 * n_vox;
    const float* spts = site_pts + static_cast<size_t>(b) * MAX_SITE_POINTS * 3;
    int32_t ns = n_site_pts[b];

    uint32_t rng = static_cast<uint32_t>(cfg.seed + b * 1000003 + p * 7919 + 17);

    float tx, ty, tz, rx, ry, rz;
    float chis[MAX_ROT_BONDS];
    if (p == 0) {
        tx = cfg.inner_cx; ty = cfg.inner_cy; tz = cfg.inner_cz;
        rx = ry = rz = 0.0f;
        for (int32_t t = 0; t < n_rot; ++t) chis[t] = 0.0f;
    } else if (p < 128) {
        tx = cfg.inner_cx + (rand_u01(rng) * 2.0f - 1.0f) * 1.8f;
        ty = cfg.inner_cy + (rand_u01(rng) * 2.0f - 1.0f) * 1.8f;
        tz = cfg.inner_cz + (rand_u01(rng) * 2.0f - 1.0f) * 1.8f;
        rx = (rand_u01(rng) * 2.0f - 1.0f) * 0.5f;
        ry = (rand_u01(rng) * 2.0f - 1.0f) * 0.5f;
        rz = (rand_u01(rng) * 2.0f - 1.0f) * 0.5f;
        for (int32_t t = 0; t < n_rot; ++t) chis[t] = (rand_u01(rng) * 2.0f - 1.0f) * 0.6f;
    } else {
        if (ns > 0) {
            int32_t sidx = p % ns;
            tx = spts[3 * sidx + 0] + (rand_u01(rng) * 2.0f - 1.0f) * 0.5f;
            ty = spts[3 * sidx + 1] + (rand_u01(rng) * 2.0f - 1.0f) * 0.5f;
            tz = spts[3 * sidx + 2] + (rand_u01(rng) * 2.0f - 1.0f) * 0.5f;
        } else {
            tx = cfg.inner_cx + (rand_u01(rng) * 2.0f - 1.0f) * cfg.inner_half_x;
            ty = cfg.inner_cy + (rand_u01(rng) * 2.0f - 1.0f) * cfg.inner_half_y;
            tz = cfg.inner_cz + (rand_u01(rng) * 2.0f - 1.0f) * cfg.inner_half_z;
        }
        // Deterministic quasi-uniform SO(3) Hopf sampling per site point (zero blind spots!)
        int32_t ridx = (ns > 0) ? (p / ns) : p;
        int32_t n_per_sp = (ns > 0) ? max(1, n_init_poses / ns) : n_init_poses;
        float u1 = (static_cast<float>(ridx) + 0.5f) / static_cast<float>(n_per_sp);
        float u2 = fmodf(static_cast<float>(ridx) * 2.39996323f, 6.2831853f);
        float u3 = fmodf(static_cast<float>(ridx) * 1.61803399f * 6.2831853f, 6.2831853f);
        float s1 = sqrtf(fmaxf(1.0f - u1, 0.0f)), s2 = sqrtf(fmaxf(u1, 0.0f));
        float qx = s1 * sinf(u2), qy = s1 * cosf(u2), qz = s2 * sinf(u3), qw = s2 * cosf(u3);
        if (qw < 0.0f) { qx = -qx; qy = -qy; qz = -qz; qw = -qw; }
        float qv = sqrtf(qx * qx + qy * qy + qz * qz);
        float ang = 2.0f * atan2f(qv, qw);
        float sc = (qv > 1e-6f) ? (ang / qv) : 0.0f;
        rx = qx * sc; ry = qy * sc; rz = qz * sc;
        for (int32_t t = 0; t < n_rot; ++t) {
            chis[t] = (p & 1) ? ((rand_u01(rng) * 2.0f - 1.0f) * 3.14159265f)
                              : ((rand_u01(rng) * 2.0f - 1.0f) * 0.6f);
        }
    }

    float cx[MAX_LIG_ATOMS], cy[MAX_LIG_ATOMS], cz[MAX_LIG_ATOMS];
    apply_pose_dof(n_lig, lig, n_rot, rot_bonds, rot_lists, tx, ty, tz, rx, ry, rz, chis, cx, cy, cz);
    float sc_val = eval_pose_grid_energy_grad(
        sp, cfg, grid_base, n_lig, lig, lig_excl_off, lig_excl_atoms,
        cx, cy, cz, nullptr, nullptr, nullptr, false
    );

    int32_t stride = 6 + n_rot;
    float* dst = dofs_out + (static_cast<size_t>(b) * n_init_poses + p) * stride;
    dst[0] = tx; dst[1] = ty; dst[2] = tz;
    dst[3] = rx; dst[4] = ry; dst[5] = rz;
    for (int32_t t = 0; t < n_rot; ++t) dst[6 + t] = chis[t];
    scores_out[static_cast<size_t>(b) * n_init_poses + p] = sc_val;
}

__global__ void refine_and_score_poses_kernel(
    int32_t batch_size,
    int32_t n_refine,
    int32_t n_rec_atoms,
    const ReceptorGridAtom* __restrict__ rec_atoms_batch,
    const GridSpec* __restrict__ specs,
    const float* __restrict__ grids,
    int32_t n_lig,
    const LigandDockAtom* __restrict__ lig,
    int32_t n_rot,
    const RotatableBond* __restrict__ rot_bonds,
    const int32_t* __restrict__ rot_lists,
    const int32_t* __restrict__ lig_excl_off,
    const int32_t* __restrict__ lig_excl_atoms,
    const DockConfig* __restrict__ cfgs,
    float* __restrict__ top_dofs,
    double* __restrict__ refined_coords_out,
    DockPoseScore* __restrict__ scores_out
) {
    int32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= batch_size || p >= n_refine) return;

    const GridSpec sp = specs[b];
    const DockConfig cfg = cfgs[b];
    int32_t n_vox = sp.nx * sp.ny * sp.nz;
    const float* grid_base = grids + static_cast<size_t>(b) * 6 * n_vox;
    const ReceptorGridAtom* rec = rec_atoms_batch + static_cast<size_t>(b) * n_rec_atoms;

    int32_t stride = 6 + n_rot;
    float* dof = top_dofs + (static_cast<size_t>(b) * n_refine + p) * stride;
    float tx = dof[0], ty = dof[1], tz = dof[2];
    float rx = dof[3], ry = dof[4], rz = dof[5];
    float chis[MAX_ROT_BONDS];
    for (int32_t t = 0; t < n_rot; ++t) chis[t] = dof[6 + t];

    float cx[MAX_LIG_ATOMS], cy[MAX_LIG_ATOMS], cz[MAX_LIG_ATOMS];
    float gx[MAX_LIG_ATOMS], gy[MAX_LIG_ATOMS], gz[MAX_LIG_ATOMS];

    apply_pose_dof(n_lig, lig, n_rot, rot_bonds, rot_lists, tx, ty, tz, rx, ry, rz, chis, cx, cy, cz);
    float cur_E = eval_pose_grid_energy_grad(
        sp, cfg, grid_base, n_lig, lig, lig_excl_off, lig_excl_atoms,
        cx, cy, cz, gx, gy, gz, true
    );

    float step = 0.025f;
    for (int32_t it = 0; it < cfg.min_steps; ++it) {
        float g_tx = 0.0f, g_ty = 0.0f, g_tz = 0.0f;
        float g_rx = 0.0f, g_ry = 0.0f, g_rz = 0.0f;
        float com_x = 0.0f, com_y = 0.0f, com_z = 0.0f;
        for (int32_t i = 0; i < n_lig; ++i) {
            com_x += cx[i]; com_y += cy[i]; com_z += cz[i];
            g_tx += gx[i]; g_ty += gy[i]; g_tz += gz[i];
        }
        com_x /= n_lig; com_y /= n_lig; com_z /= n_lig;
        for (int32_t i = 0; i < n_lig; ++i) {
            float dx = cx[i] - com_x, dy = cy[i] - com_y, dz = cz[i] - com_z;
            g_rx += dy * gz[i] - dz * gy[i];
            g_ry += dz * gx[i] - dx * gz[i];
            g_rz += dx * gy[i] - dy * gx[i];
        }
        float g_chi[MAX_ROT_BONDS];
        for (int32_t t = 0; t < n_rot; ++t) {
            const RotatableBond rb = rot_bonds[t];
            float px = cx[rb.atom_a], py = cy[rb.atom_a], pz = cz[rb.atom_a];
            float ux = cx[rb.atom_b] - px, uy = cy[rb.atom_b] - py, uz = cz[rb.atom_b] - pz;
            float ulen = sqrtf(ux * ux + uy * uy + uz * uz);
            float tau = 0.0f;
            if (ulen > 1e-6f) {
                ux /= ulen; uy /= ulen; uz /= ulen;
                for (int32_t k = 0; k < rb.mask_len; ++k) {
                    int32_t ai = rot_lists[rb.mask_offset + k];
                    float dx = cx[ai] - px, dy = cy[ai] - py, dz = cz[ai] - pz;
                    tau += ux * (dy * gz[ai] - dz * gy[ai]) + uy * (dz * gx[ai] - dx * gz[ai]) + uz * (dx * gy[ai] - dy * gx[ai]);
                }
            }
            g_chi[t] = tau;
        }

        float gnorm = sqrtf(g_tx * g_tx + g_ty * g_ty + g_tz * g_tz +
                            0.25f * (g_rx * g_rx + g_ry * g_ry + g_rz * g_rz));
        for (int32_t t = 0; t < n_rot; ++t) gnorm = hypotf(gnorm, 0.25f * g_chi[t]);
        if (gnorm < 1e-3f) break;

        float sc = fminf(step, 0.35f / gnorm);
        float n_tx = tx - sc * g_tx, n_ty = ty - sc * g_ty, n_tz = tz - sc * g_tz;
        float n_rx = rx - sc * 0.15f * g_rx, n_ry = ry - sc * 0.15f * g_ry, n_rz = rz - sc * 0.15f * g_rz;
        float n_chis[MAX_ROT_BONDS];
        for (int32_t t = 0; t < n_rot; ++t) n_chis[t] = chis[t] - sc * 0.2f * g_chi[t];

        float n_cx[MAX_LIG_ATOMS], n_cy[MAX_LIG_ATOMS], n_cz[MAX_LIG_ATOMS];
        float n_gx[MAX_LIG_ATOMS], n_gy[MAX_LIG_ATOMS], n_gz[MAX_LIG_ATOMS];
        apply_pose_dof(n_lig, lig, n_rot, rot_bonds, rot_lists, n_tx, n_ty, n_tz, n_rx, n_ry, n_rz, n_chis, n_cx, n_cy, n_cz);
        float n_E = eval_pose_grid_energy_grad(
            sp, cfg, grid_base, n_lig, lig, lig_excl_off, lig_excl_atoms,
            n_cx, n_cy, n_cz, n_gx, n_gy, n_gz, true
        );
        if (n_E < cur_E) {
            tx = n_tx; ty = n_ty; tz = n_tz;
            rx = n_rx; ry = n_ry; rz = n_rz;
            for (int32_t t = 0; t < n_rot; ++t) chis[t] = n_chis[t];
            for (int32_t i = 0; i < n_lig; ++i) {
                cx[i] = n_cx[i]; cy[i] = n_cy[i]; cz[i] = n_cz[i];
                gx[i] = n_gx[i]; gy[i] = n_gy[i]; gz[i] = n_gz[i];
            }
            cur_E = n_E;
            step = fminf(step * 1.2f, 0.25f);
        } else {
            step *= 0.4f;
            if (step < 1e-5f) break;
        }
    }

    // 20-step direct exact-atom local polish (eliminates 0.5 A grid discretization error on H-bonds & vdW!)
    float pstep = 0.015f;
    for (int32_t pit = 0; pit < 20; ++pit) {
        float agx[MAX_LIG_ATOMS], agy[MAX_LIG_ATOMS], agz[MAX_LIG_ATOMS];
        float cur_aE = 0.0f;
        for (int32_t i = 0; i < n_lig; ++i) {
            agx[i] = agy[i] = agz[i] = 0.0f;
            const LigandDockAtom la = lig[i];
            float lvsc = (fabsf(la.charge) <= cfg.lig_ccut || cfg.lig_ccut < 0.0f) ? cfg.lig_vscale : 1.0f;
            float sig_i = la.sigma * lvsc;
            for (int32_t j = 0; j < n_rec_atoms; ++j) {
                const ReceptorGridAtom ra = rec[j];
                float dx = cx[i] - ra.x, dy = cy[i] - ra.y, dz = cz[i] - ra.z;
                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 81.0f) continue;
                float rvsc = sp.use_per_atom_scale ? ra.atom_vscale : ((fabsf(ra.charge) <= sp.recep_ccut || sp.recep_ccut < 0.0f) ? sp.recep_vscale : 1.0f);
                float r2_s = fmaxf(r2, 0.36f);
                float r = sqrtf(r2_s);
                float sig = sqrtf(sig_i * ra.sigma * rvsc);
                float eps = sqrtf(fmaxf(la.epsilon * ra.epsilon, 0.0f));
                float sr2 = (sig * sig) / r2_s;
                float sr6 = sr2 * sr2 * sr2;
                float ev = 4.0f * eps * (sr6 * sr6 - sr6);
                float dE_dr_over_r = 0.0f;
                if (ev < 15.0f) {
                    cur_aE += 0.8f * ev;
                    dE_dr_over_r += -0.8f * 24.0f * eps * (2.0f * sr6 * sr6 - sr6) / r2_s;
                } else {
                    cur_aE += 0.8f * 15.0f;
                    dE_dr_over_r += -20.0f / r2_s;
                }
                float eps_r = fmaxf(4.0f * r, 4.0f);
                float ee = (COUL_F * la.charge * ra.charge) / (eps_r * r);
                cur_aE += 0.8f * ee;
                dE_dr_over_r += -0.8f * 2.0f * ee / r2_s;
                bool pair_hb = ((la.hbond_role == 2 || la.hbond_role == 3) && (ra.hbond_role == 1 || ra.hbond_role == 3)) ||
                               ((la.hbond_role == 1 || la.hbond_role == 3) && (ra.hbond_role == 2 || ra.hbond_role == 3));
                if (pair_hb && r > 1.35f && r < 2.95f) {
                    float d = (r - 1.95f) / 0.45f;
                    float ex = expf(-0.5f * d * d);
                    cur_aE += -1.0f * ex;
                    dE_dr_over_r += (1.0f * ex * d / 0.45f) / r;
                }
                agx[i] += dE_dr_over_r * dx; agy[i] += dE_dr_over_r * dy; agz[i] += dE_dr_over_r * dz;
            }
        }
        float g_tx = 0.0f, g_ty = 0.0f, g_tz = 0.0f, g_rx = 0.0f, g_ry = 0.0f, g_rz = 0.0f;
        float com_x = 0.0f, com_y = 0.0f, com_z = 0.0f;
        for (int32_t i = 0; i < n_lig; ++i) {
            com_x += cx[i]; com_y += cy[i]; com_z += cz[i];
            g_tx += agx[i]; g_ty += agy[i]; g_tz += agz[i];
        }
        com_x /= n_lig; com_y /= n_lig; com_z /= n_lig;
        for (int32_t i = 0; i < n_lig; ++i) {
            float dx = cx[i] - com_x, dy = cy[i] - com_y, dz = cz[i] - com_z;
            g_rx += dy * agz[i] - dz * agy[i];
            g_ry += dz * agx[i] - dx * agz[i];
            g_rz += dx * agy[i] - dy * agx[i];
        }
        float gn = sqrtf(g_tx*g_tx + g_ty*g_ty + g_tz*g_tz + 0.25f*(g_rx*g_rx + g_ry*g_ry + g_rz*g_rz));
        if (gn < 1e-2f) break;
        float sc = fminf(pstep, 0.12f / gn);
        tx -= sc * g_tx; ty -= sc * g_ty; tz -= sc * g_tz;
        rx -= sc * 0.1f * g_rx; ry -= sc * 0.1f * g_ry; rz -= sc * 0.1f * g_rz;
        apply_pose_dof(n_lig, lig, n_rot, rot_bonds, rot_lists, tx, ty, tz, rx, ry, rz, chis, cx, cy, cz);
    }

    float evdw = 0.0f, ecoul = 0.0f, ehbond = 0.0f, elipo = 0.0f, emetal = 0.0f, eint = 0.0f;
    int32_t n_buried_lipo = 0;
    for (int32_t i = 0; i < n_lig; ++i) {
        const LigandDockAtom la = lig[i];
        float lvsc = (fabsf(la.charge) <= cfg.lig_ccut || cfg.lig_ccut < 0.0f) ? cfg.lig_vscale : 1.0f;
        float sig_i = la.sigma * lvsc;
        int32_t lipo_contacts_i = 0;

        for (int32_t j = 0; j < n_rec_atoms; ++j) {
            const ReceptorGridAtom ra = rec[j];
            float dx = cx[i] - ra.x, dy = cy[i] - ra.y, dz = cz[i] - ra.z;
            float r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 144.0f) continue;

            float rvsc = 1.0f;
            if (sp.use_per_atom_scale) rvsc = ra.atom_vscale;
            else if (fabsf(ra.charge) <= sp.recep_ccut || sp.recep_ccut < 0.0f) rvsc = sp.recep_vscale;
            float sig_j = ra.sigma * rvsc;

            float r = sqrtf(fmaxf(r2, 0.04f));
            bool pair_hb = ((la.hbond_role == 2 || la.hbond_role == 3) && (ra.hbond_role == 1 || ra.hbond_role == 3)) ||
                           ((la.hbond_role == 1 || la.hbond_role == 3) && (ra.hbond_role == 2 || ra.hbond_role == 3));

            float sig = sqrtf(sig_i * sig_j);
            float eps = sqrtf(fmaxf(la.epsilon * ra.epsilon, 0.0f));
            float sr2 = (sig * sig) / fmaxf(r2, 0.25f);
            float sr6 = sr2 * sr2 * sr2;
            float vdw_cap = pair_hb ? 1.5f : 12.0f;
            evdw += fminf(4.0f * eps * (sr6 * sr6 - sr6), vdw_cap);

            float eps_r = fmaxf(4.0f * r, 4.0f);
            ecoul += (COUL_F * la.charge * ra.charge) / (eps_r * r);

            if (pair_hb && r > 1.35f && r < 2.85f) {
                float d = (r - 1.95f) / 0.45f;
                ehbond += -0.28f * expf(-0.5f * d * d);
            }
            if (ra.hbond_role == 4 && (la.hbond_role == 2 || la.hbond_role == 3) && r > 1.6f && r < 2.9f) {
                float d = (r - 2.15f) / 0.40f;
                emetal += -2.2f * expf(-0.5f * d * d);
            }
            if (la.lipo_weight > 0.0f && ra.lipo_weight > 0.0f && r < 5.5f) {
                float w = (r <= 3.8f) ? 1.0f : (5.5f - r) / 1.7f;
                elipo += -0.028f * la.lipo_weight * ra.lipo_weight * w;
                if (r < 4.5f) lipo_contacts_i++;
            }
        }
        if (la.lipo_weight > 0.0f && lipo_contacts_i >= 4) n_buried_lipo++;
    }
    for (int32_t i = 0; i < n_lig; ++i) {
        for (int32_t j = i + 1; j < n_lig; ++j) {
            if (lig_is_excluded(i, j, lig_excl_off, lig_excl_atoms)) continue;
            float dx = cx[i] - cx[j], dy = cy[i] - cy[j], dz = cz[i] - cz[j];
            float r2 = dx * dx + dy * dy + dz * dz + 0.16f;
            float sig = sqrtf(lig[i].sigma * lig[j].sigma) * 0.85f;
            if (r2 > sig * sig * 4.0f) continue;
            float eps = sqrtf(fmaxf(lig[i].epsilon * lig[j].epsilon, 0.0f));
            float sr2 = (sig * sig) / r2;
            float sr6 = sr2 * sr2 * sr2;
            float ev = 4.0f * eps * (sr6 * sr6 - sr6);
            if (ev > 0.0f) eint += ev;
        }
    }

    float erewards = -0.105f * fminf(static_cast<float>(n_buried_lipo), 20.0f);
    float erotb = 0.20f * fmaxf(0.0f, fminf(static_cast<float>(cfg.n_rotatable_penalty - 2), 10.0f));
    float gscore = 0.065f * evdw + 0.130f * ecoul + elipo + ehbond + emetal + erewards + erotb;
    float emodel = 0.8f * (evdw + ecoul) + gscore + 0.3f * eint;

    DockPoseScore sc;
    sc.gscore = gscore; sc.ecoul = ecoul; sc.evdw = evdw;
    sc.ehbond = ehbond; sc.elipo = elipo; sc.emetal = emetal;
    sc.erotb = erotb; sc.einternal = eint; sc.emodel = emodel;
    scores_out[static_cast<size_t>(b) * n_refine + p] = sc;

    double* dst = refined_coords_out + (static_cast<size_t>(b) * n_refine + p) * n_lig * 3;
    for (int32_t i = 0; i < n_lig; ++i) {
        dst[3 * i + 0] = static_cast<double>(cx[i]);
        dst[3 * i + 1] = static_cast<double>(cy[i]);
        dst[3 * i + 2] = static_cast<double>(cz[i]);
    }
}

static void detect_cavity_site_points(
    int32_t n_rec_atoms,
    const ReceptorGridAtom* rec,
    const DockConfig& cfg,
    float* site_pts_out,
    int32_t& n_pts_out
) {
    struct Cand { float score; float x, y, z; };
    std::vector<Cand> cands;
    float step = 1.0f;
    for (float x = cfg.inner_cx - cfg.inner_half_x; x <= cfg.inner_cx + cfg.inner_half_x; x += step) {
        for (float y = cfg.inner_cy - cfg.inner_half_y; y <= cfg.inner_cy + cfg.inner_half_y; y += step) {
            for (float z = cfg.inner_cz - cfg.inner_half_z; z <= cfg.inner_cz + cfg.inner_half_z; z += step) {
                float dmin2 = 1e9f;
                int32_t enclosure = 0;
                for (int32_t j = 0; j < n_rec_atoms; ++j) {
                    float dx = x - rec[j].x, dy = y - rec[j].y, dz = z - rec[j].z;
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < dmin2) dmin2 = r2;
                    if (r2 < 36.0f) enclosure++;
                }
                if (dmin2 >= 3.24f && dmin2 <= 30.25f && enclosure >= 12) {
                    float dc2 = (x - cfg.inner_cx) * (x - cfg.inner_cx) +
                                (y - cfg.inner_cy) * (y - cfg.inner_cy) +
                                (z - cfg.inner_cz) * (z - cfg.inner_cz);
                    float sc = static_cast<float>(enclosure) - 1.5f * dc2;
                    cands.push_back({sc, x, y, z});
                }
            }
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    n_pts_out = std::min<int32_t>(static_cast<int32_t>(cands.size()), MAX_SITE_POINTS);
    for (int32_t i = 0; i < n_pts_out; ++i) {
        site_pts_out[3 * i + 0] = cands[i].x;
        site_pts_out[3 * i + 1] = cands[i].y;
        site_pts_out[3 * i + 2] = cands[i].z;
    }
}

int build_receptor_grids_gpu(
    int32_t batch_size, int32_t n_rec_atoms,
    const ReceptorGridAtom* h_rec_atoms_batch, const GridSpec* h_specs,
    int32_t device_id, float* h_grids_out
) {
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;
    int32_t n_vox = h_specs[0].nx * h_specs[0].ny * h_specs[0].nz;
    ReceptorGridAtom* d_rec = nullptr; GridSpec* d_specs = nullptr; float* d_grids = nullptr;
    size_t rec_bytes = sizeof(ReceptorGridAtom) * static_cast<size_t>(batch_size) * n_rec_atoms;
    size_t grid_bytes = sizeof(float) * static_cast<size_t>(batch_size) * 6 * n_vox;
    cudaMalloc(&d_rec, rec_bytes); cudaMalloc(&d_specs, sizeof(GridSpec) * batch_size); cudaMalloc(&d_grids, grid_bytes);
    cudaMemcpy(d_rec, h_rec_atoms_batch, rec_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_specs, h_specs, sizeof(GridSpec) * batch_size, cudaMemcpyHostToDevice);
    build_receptor_grids_kernel<<<dim3((n_vox + 255) / 256, batch_size), 256>>>(batch_size, n_rec_atoms, d_rec, d_specs, d_grids);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(h_grids_out, d_grids, grid_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_rec); cudaFree(d_specs); cudaFree(d_grids);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int dock_ligand_batch_gpu(
    int32_t batch_size, int32_t n_rec_atoms,
    const ReceptorGridAtom* h_rec_atoms_batch, const GridSpec* h_specs,
    int32_t n_lig_atoms, const LigandDockAtom* h_lig_atoms,
    int32_t n_rot_bonds, const RotatableBond* h_rot_bonds,
    const int32_t* h_rot_atom_lists, int32_t n_rot_atom_total,
    int32_t n_lig_excl_total, const int32_t* h_lig_excl_offsets, const int32_t* h_lig_excl_atoms,
    const DockConfig* h_cfgs, double* h_out_coords, DockPoseScore* h_out_scores, int32_t* h_out_counts
) {
    if (n_lig_atoms > MAX_LIG_ATOMS || n_rot_bonds > MAX_ROT_BONDS) return -2;
    if (cudaSetDevice(h_cfgs[0].device_id) != cudaSuccess) return -1;

    int32_t n_vox = h_specs[0].nx * h_specs[0].ny * h_specs[0].nz;
    int32_t n_init = h_cfgs[0].n_init_poses;
    int32_t n_refine = std::min(h_cfgs[0].n_refine_poses, n_init);
    int32_t max_out = h_cfgs[0].n_out_poses;
    int32_t stride = 6 + n_rot_bonds;

    std::vector<float> h_site_pts(static_cast<size_t>(batch_size) * MAX_SITE_POINTS * 3, 0.0f);
    std::vector<int32_t> h_n_site_pts(batch_size, 0);
    for (int32_t b = 0; b < batch_size; ++b) {
        detect_cavity_site_points(
            n_rec_atoms, h_rec_atoms_batch + static_cast<size_t>(b) * n_rec_atoms,
            h_cfgs[b], &h_site_pts[static_cast<size_t>(b) * MAX_SITE_POINTS * 3], h_n_site_pts[b]
        );
    }

    ReceptorGridAtom* d_rec = nullptr; GridSpec* d_specs = nullptr;
    float *d_grids = nullptr, *d_site_pts = nullptr; int32_t* d_n_site_pts = nullptr;
    LigandDockAtom* d_lig = nullptr; RotatableBond* d_rot = nullptr;
    int32_t *d_rot_lists = nullptr, *d_excl_off = nullptr, *d_excl_atoms = nullptr;
    DockConfig* d_cfgs = nullptr;
    float *d_init_dofs = nullptr, *d_init_scores = nullptr, *d_top_dofs = nullptr;
    double* d_ref_coords = nullptr; DockPoseScore* d_ref_scores = nullptr;

    cudaMalloc(&d_rec, sizeof(ReceptorGridAtom) * static_cast<size_t>(batch_size) * n_rec_atoms);
    cudaMalloc(&d_specs, sizeof(GridSpec) * batch_size);
    cudaMalloc(&d_grids, sizeof(float) * static_cast<size_t>(batch_size) * 6 * n_vox);
    cudaMalloc(&d_site_pts, sizeof(float) * h_site_pts.size());
    cudaMalloc(&d_n_site_pts, sizeof(int32_t) * batch_size);
    cudaMalloc(&d_lig, sizeof(LigandDockAtom) * n_lig_atoms);
    if (n_rot_bonds > 0) { cudaMalloc(&d_rot, sizeof(RotatableBond) * n_rot_bonds); cudaMemcpy(d_rot, h_rot_bonds, sizeof(RotatableBond) * n_rot_bonds, cudaMemcpyHostToDevice); }
    if (n_rot_atom_total > 0) { cudaMalloc(&d_rot_lists, sizeof(int32_t) * n_rot_atom_total); cudaMemcpy(d_rot_lists, h_rot_atom_lists, sizeof(int32_t) * n_rot_atom_total, cudaMemcpyHostToDevice); }
    cudaMalloc(&d_excl_off, sizeof(int32_t) * (n_lig_atoms + 1));
    cudaMemcpy(d_excl_off, h_lig_excl_offsets, sizeof(int32_t) * (n_lig_atoms + 1), cudaMemcpyHostToDevice);
    if (n_lig_excl_total > 0) { cudaMalloc(&d_excl_atoms, sizeof(int32_t) * n_lig_excl_total); cudaMemcpy(d_excl_atoms, h_lig_excl_atoms, sizeof(int32_t) * n_lig_excl_total, cudaMemcpyHostToDevice); }
    cudaMalloc(&d_cfgs, sizeof(DockConfig) * batch_size);
    cudaMalloc(&d_init_dofs, sizeof(float) * static_cast<size_t>(batch_size) * n_init * stride);
    cudaMalloc(&d_init_scores, sizeof(float) * static_cast<size_t>(batch_size) * n_init);
    cudaMalloc(&d_top_dofs, sizeof(float) * static_cast<size_t>(batch_size) * n_refine * stride);
    cudaMalloc(&d_ref_coords, sizeof(double) * static_cast<size_t>(batch_size) * n_refine * n_lig_atoms * 3);
    cudaMalloc(&d_ref_scores, sizeof(DockPoseScore) * static_cast<size_t>(batch_size) * n_refine);

    cudaMemcpy(d_rec, h_rec_atoms_batch, sizeof(ReceptorGridAtom) * static_cast<size_t>(batch_size) * n_rec_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_specs, h_specs, sizeof(GridSpec) * batch_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_site_pts, h_site_pts.data(), sizeof(float) * h_site_pts.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_n_site_pts, h_n_site_pts.data(), sizeof(int32_t) * batch_size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lig, h_lig_atoms, sizeof(LigandDockAtom) * n_lig_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cfgs, h_cfgs, sizeof(DockConfig) * batch_size, cudaMemcpyHostToDevice);

    build_receptor_grids_kernel<<<dim3((n_vox + 255) / 256, batch_size), 256>>>(batch_size, n_rec_atoms, d_rec, d_specs, d_grids);
    rough_dock_search_kernel<<<dim3((n_init + 127) / 128, batch_size), 128>>>(
        batch_size, n_init, d_specs, d_grids, d_site_pts, d_n_site_pts,
        n_lig_atoms, d_lig, n_rot_bonds, d_rot, d_rot_lists, d_excl_off, d_excl_atoms,
        d_cfgs, d_init_dofs, d_init_scores
    );
    cudaDeviceSynchronize();

    std::vector<float> h_init_scores(static_cast<size_t>(batch_size) * n_init);
    std::vector<float> h_init_dofs(static_cast<size_t>(batch_size) * n_init * stride);
    std::vector<float> h_top_dofs(static_cast<size_t>(batch_size) * n_refine * stride);
    cudaMemcpy(h_init_scores.data(), d_init_scores, sizeof(float) * h_init_scores.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_init_dofs.data(), d_init_dofs, sizeof(float) * h_init_dofs.size(), cudaMemcpyDeviceToHost);

    for (int32_t b = 0; b < batch_size; ++b) {
        std::vector<int32_t> order(n_init);
        std::iota(order.begin(), order.end(), 0);
        const float* sc_b = &h_init_scores[static_cast<size_t>(b) * n_init];
        std::partial_sort(order.begin(), order.begin() + n_refine, order.end(),
                          [&](int32_t i, int32_t j) { return sc_b[i] < sc_b[j]; });
        for (int32_t r = 0; r < n_refine; ++r) {
            int32_t src_p = order[r];
            std::copy_n(&h_init_dofs[(static_cast<size_t>(b) * n_init + src_p) * stride],
                        stride, &h_top_dofs[(static_cast<size_t>(b) * n_refine + r) * stride]);
        }
    }
    cudaMemcpy(d_top_dofs, h_top_dofs.data(), sizeof(float) * h_top_dofs.size(), cudaMemcpyHostToDevice);

    refine_and_score_poses_kernel<<<dim3((n_refine + 63) / 64, batch_size), 64>>>(
        batch_size, n_refine, n_rec_atoms, d_rec, d_specs, d_grids,
        n_lig_atoms, d_lig, n_rot_bonds, d_rot, d_rot_lists, d_excl_off, d_excl_atoms,
        d_cfgs, d_top_dofs, d_ref_coords, d_ref_scores
    );
    cudaError_t err = cudaDeviceSynchronize();

    std::vector<double> h_ref_coords(static_cast<size_t>(batch_size) * n_refine * n_lig_atoms * 3);
    std::vector<DockPoseScore> h_ref_scores(static_cast<size_t>(batch_size) * n_refine);
    cudaMemcpy(h_ref_coords.data(), d_ref_coords, sizeof(double) * h_ref_coords.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref_scores.data(), d_ref_scores, sizeof(DockPoseScore) * h_ref_scores.size(), cudaMemcpyDeviceToHost);

    for (int32_t b = 0; b < batch_size; ++b) {
        std::vector<int32_t> order(n_refine);
        std::iota(order.begin(), order.end(), 0);
        const DockPoseScore* sc_b = &h_ref_scores[static_cast<size_t>(b) * n_refine];
        std::sort(order.begin(), order.end(), [&](int32_t i, int32_t j) { return sc_b[i].emodel < sc_b[j].emodel; });

        float rmsd_cut = h_cfgs[b].rmsd_dedup;
        float cv_cut = h_cfgs[b].cv_cutoff;
        int32_t kept = 0;
        std::vector<int32_t> kept_idx;
        for (int32_t p : order) {
            if (kept >= max_out) break;
            const DockPoseScore& s = sc_b[p];
            if (!std::isfinite(s.gscore)) continue;
            if (cv_cut > 0.0f && (s.evdw + s.ecoul) > cv_cut && kept > 0) continue;

            const double* pc = &h_ref_coords[(static_cast<size_t>(b) * n_refine + p) * n_lig_atoms * 3];
            bool dup = false;
            if (rmsd_cut > 0.0f) {
                for (int32_t kp : kept_idx) {
                    const double* kc = &h_ref_coords[(static_cast<size_t>(b) * n_refine + kp) * n_lig_atoms * 3];
                    double sum2 = 0.0; int32_t nh = 0;
                    for (int32_t i = 0; i < n_lig_atoms; ++i) {
                        if (!h_lig_atoms[i].is_heavy) continue;
                        nh++;
                        double dx = pc[3 * i + 0] - kc[3 * i + 0], dy = pc[3 * i + 1] - kc[3 * i + 1], dz = pc[3 * i + 2] - kc[3 * i + 2];
                        sum2 += dx * dx + dy * dy + dz * dz;
                    }
                    if (nh > 0 && std::sqrt(sum2 / nh) < rmsd_cut) { dup = true; break; }
                }
            }
            if (dup) continue;
            kept_idx.push_back(p);
            h_out_scores[static_cast<size_t>(b) * max_out + kept] = s;
            std::copy_n(pc, n_lig_atoms * 3, &h_out_coords[(static_cast<size_t>(b) * max_out + kept) * n_lig_atoms * 3]);
            kept++;
        }
        h_out_counts[b] = kept;
    }

    cudaFree(d_rec); cudaFree(d_specs); cudaFree(d_grids); cudaFree(d_site_pts); cudaFree(d_n_site_pts);
    cudaFree(d_lig); cudaFree(d_rot); cudaFree(d_rot_lists); cudaFree(d_excl_off); cudaFree(d_excl_atoms);
    cudaFree(d_cfgs); cudaFree(d_init_dofs); cudaFree(d_init_scores); cudaFree(d_top_dofs);
    cudaFree(d_ref_coords); cudaFree(d_ref_scores);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

} // namespace cuda_ifd
