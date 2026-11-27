#include "cuda_ifd/opls_vsgb.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>

namespace cuda_ifd {

// Energy term indices inside device buffer [batch * 12]
enum EnergyIdx {
    E_STRETCH = 0,
    E_BEND = 1,
    E_TORSION = 2,
    E_IMPROPER = 3,
    E_VDW14 = 4,
    E_ELEC14 = 5,
    E_VDW = 6,
    E_ELEC = 7,
    E_GB = 8,
    E_NP = 9,
    E_RESTR = 10
};

__device__ __forceinline__ bool is_excluded(
    int32_t i, int32_t j,
    const int32_t* __restrict__ excl_offsets,
    const int32_t* __restrict__ excl_atoms
) {
    int32_t lo = excl_offsets[i];
    int32_t hi = excl_offsets[i + 1] - 1;
    while (lo <= hi) {
        int32_t mid = (lo + hi) >> 1;
        int32_t val = excl_atoms[mid];
        if (val == j) return true;
        if (val < j) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

__global__ void stretch_kernel(
    int32_t batch_size, int32_t n_atoms, int32_t n_stretch,
    const StretchTerm* __restrict__ terms,
    const double* __restrict__ coords,
    double* __restrict__ forces,
    double* __restrict__ energies
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_stretch || b >= batch_size) return;

    const StretchTerm t = terms[tid];
    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    double* f = forces + static_cast<size_t>(b) * n_atoms * 3;

    double dx = c[3 * t.i + 0] - c[3 * t.j + 0];
    double dy = c[3 * t.i + 1] - c[3 * t.j + 1];
    double dz = c[3 * t.i + 2] - c[3 * t.j + 2];
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    double dr = r - t.r0;
    double e = t.k * dr * dr;
    atomicAdd(&energies[b * 12 + E_STRETCH], e);

    if (r > 1e-12) {
        double scale = -2.0 * t.k * dr / r;
        double fx = scale * dx, fy = scale * dy, fz = scale * dz;
        atomicAdd(&f[3 * t.i + 0], fx);
        atomicAdd(&f[3 * t.i + 1], fy);
        atomicAdd(&f[3 * t.i + 2], fz);
        atomicAdd(&f[3 * t.j + 0], -fx);
        atomicAdd(&f[3 * t.j + 1], -fy);
        atomicAdd(&f[3 * t.j + 2], -fz);
    }
}

__global__ void bend_kernel(
    int32_t batch_size, int32_t n_atoms, int32_t n_bend,
    const BendTerm* __restrict__ terms,
    const double* __restrict__ coords,
    double* __restrict__ forces,
    double* __restrict__ energies
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_bend || b >= batch_size) return;

    const BendTerm t = terms[tid];
    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    double* f = forces + static_cast<size_t>(b) * n_atoms * 3;

    double v1x = c[3 * t.i + 0] - c[3 * t.j + 0];
    double v1y = c[3 * t.i + 1] - c[3 * t.j + 1];
    double v1z = c[3 * t.i + 2] - c[3 * t.j + 2];
    double v2x = c[3 * t.k + 0] - c[3 * t.j + 0];
    double v2y = c[3 * t.k + 1] - c[3 * t.j + 1];
    double v2z = c[3 * t.k + 2] - c[3 * t.j + 2];

    double d1 = sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
    double d2 = sqrt(v2x * v2x + v2y * v2y + v2z * v2z);
    if (d1 < 1e-12 || d2 < 1e-12) return;

    double inv_d1 = 1.0 / d1, inv_d2 = 1.0 / d2;
    double u1x = v1x * inv_d1, u1y = v1y * inv_d1, u1z = v1z * inv_d1;
    double u2x = v2x * inv_d2, u2y = v2y * inv_d2, u2z = v2z * inv_d2;

    double cos_th = u1x * u2x + u1y * u2y + u1z * u2z;
    cos_th = fmax(-1.0, fmin(1.0, cos_th));
    double th = acos(cos_th);
    double dth = th - t.theta0;
    double e = t.k_theta * dth * dth;
    atomicAdd(&energies[b * 12 + E_BEND], e);

    double sin_th = sqrt(fmax(1.0 - cos_th * cos_th, 1e-16));
    double coeff = 2.0 * t.k_theta * dth / sin_th; // -dE/d(cos_th) = +2*k*dth/sin_th

    double fix = coeff * (u2x - cos_th * u1x) * inv_d1;
    double fiy = coeff * (u2y - cos_th * u1y) * inv_d1;
    double fiz = coeff * (u2z - cos_th * u1z) * inv_d1;

    double fkx = coeff * (u1x - cos_th * u2x) * inv_d2;
    double fky = coeff * (u1y - cos_th * u2y) * inv_d2;
    double fkz = coeff * (u1z - cos_th * u2z) * inv_d2;

    atomicAdd(&f[3 * t.i + 0], fix);
    atomicAdd(&f[3 * t.i + 1], fiy);
    atomicAdd(&f[3 * t.i + 2], fiz);
    atomicAdd(&f[3 * t.k + 0], fkx);
    atomicAdd(&f[3 * t.k + 1], fky);
    atomicAdd(&f[3 * t.k + 2], fkz);
    atomicAdd(&f[3 * t.j + 0], -(fix + fkx));
    atomicAdd(&f[3 * t.j + 1], -(fiy + fky));
    atomicAdd(&f[3 * t.j + 2], -(fiz + fkz));
}

__device__ __forceinline__ void apply_dihedral_force(
    int32_t i, int32_t j, int32_t k, int32_t l,
    const double* __restrict__ c,
    double* __restrict__ f,
    double& phi_out,
    double dE_dphi_calc_later_unused,
    bool compute_force,
    double dE_dphi
) {
    // helper unused directly; see torsion_kernel & improper_kernel
}

__device__ __forceinline__ void eval_dihedral_geom(
    const double* __restrict__ c,
    int32_t i, int32_t j, int32_t k, int32_t l,
    double& phi,
    double& g_norm,
    double& fg_over_g2,
    double& hg_over_g2,
    double& ax, double& ay, double& az, double& a2,
    double& bx, double& by, double& bz, double& b2
) {
    // f = ri - rj, g = rj - rk, h = rl - rk
    double fx = c[3 * i + 0] - c[3 * j + 0];
    double fy = c[3 * i + 1] - c[3 * j + 1];
    double fz = c[3 * i + 2] - c[3 * j + 2];

    double gx = c[3 * j + 0] - c[3 * k + 0];
    double gy = c[3 * j + 1] - c[3 * k + 1];
    double gz = c[3 * j + 2] - c[3 * k + 2];

    double hx = c[3 * l + 0] - c[3 * k + 0];
    double hy = c[3 * l + 1] - c[3 * k + 1];
    double hz = c[3 * l + 2] - c[3 * k + 2];

    // A = f x g, B = h x g
    ax = fy * gz - fz * gy;
    ay = fz * gx - fx * gz;
    az = fx * gy - fy * gx;

    bx = hy * gz - hz * gy;
    by = hz * gx - hx * gz;
    bz = hx * gy - hy * gx;

    a2 = ax * ax + ay * ay + az * az;
    b2 = bx * bx + by * by + bz * bz;
    double g2 = gx * gx + gy * gy + gz * gz;
    g_norm = sqrt(g2);

    // (A x B) . g
    double axb_x = ay * bz - az * by;
    double axb_y = az * bx - ax * bz;
    double axb_z = ax * by - ay * bx;
    double y = -(axb_x * gx + axb_y * gy + axb_z * gz) / fmax(g_norm, 1e-12);
    double x = ax * bx + ay * by + az * bz;
    phi = atan2(y, x);

    double inv_g2 = 1.0 / fmax(g2, 1e-12);
    fg_over_g2 = (fx * gx + fy * gy + fz * gz) * inv_g2;
    hg_over_g2 = (hx * gx + hy * gy + hz * gz) * inv_g2;
}

__device__ __forceinline__ void scatter_dihedral_forces(
    double* __restrict__ f,
    int32_t i, int32_t j, int32_t k, int32_t l,
    double dE_dphi,
    double g_norm, double fg_over_g2, double hg_over_g2,
    double ax, double ay, double az, double a2,
    double bx, double by, double bz, double b2
) {
    if (a2 < 1e-16 || b2 < 1e-16) return;
    // grad_i phi = -(g_norm / a2) * A; F_i = -dE_dphi * grad_i phi = +(dE_dphi * g_norm / a2) * A
    double ci = dE_dphi * g_norm / a2;
    double cl = -dE_dphi * g_norm / b2;

    double fix = ci * ax, fiy = ci * ay, fiz = ci * az;
    double flx = cl * bx, fly = cl * by, flz = cl * bz;

    // F_j = -(fg/g^2 + 1) F_i - (hg/g^2) F_l
    double fjx = -(fg_over_g2 + 1.0) * fix - hg_over_g2 * flx;
    double fjy = -(fg_over_g2 + 1.0) * fiy - hg_over_g2 * fly;
    double fjz = -(fg_over_g2 + 1.0) * fiz - hg_over_g2 * flz;

    double fkx = -(fix + fjx + flx);
    double fky = -(fiy + fjy + fly);
    double fkz = -(fiz + fjz + flz);

    atomicAdd(&f[3 * i + 0], fix); atomicAdd(&f[3 * i + 1], fiy); atomicAdd(&f[3 * i + 2], fiz);
    atomicAdd(&f[3 * j + 0], fjx); atomicAdd(&f[3 * j + 1], fjy); atomicAdd(&f[3 * j + 2], fjz);
    atomicAdd(&f[3 * k + 0], fkx); atomicAdd(&f[3 * k + 1], fky); atomicAdd(&f[3 * k + 2], fkz);
    atomicAdd(&f[3 * l + 0], flx); atomicAdd(&f[3 * l + 1], fly); atomicAdd(&f[3 * l + 2], flz);
}

__global__ void torsion_kernel(
    int32_t batch_size, int32_t n_atoms, int32_t n_torsion,
    const TorsionTerm* __restrict__ terms,
    const double* __restrict__ coords,
    double* __restrict__ forces,
    double* __restrict__ energies
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_torsion || b >= batch_size) return;

    const TorsionTerm t = terms[tid];
    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    double* f = forces + static_cast<size_t>(b) * n_atoms * 3;

    double phi, g_norm, fg_g2, hg_g2, ax, ay, az, a2, bx, by, bz, b2;
    eval_dihedral_geom(c, t.i, t.j, t.k, t.l, phi, g_norm, fg_g2, hg_g2, ax, ay, az, a2, bx, by, bz, b2);

    double e = 0.5 * (
        t.v1 * (1.0 + cos(phi)) +
        t.v2 * (1.0 - cos(2.0 * phi)) +
        t.v3 * (1.0 + cos(3.0 * phi)) +
        t.v4 * (1.0 - cos(4.0 * phi))
    );
    atomicAdd(&energies[b * 12 + E_TORSION], e);

    double dE_dphi = 0.5 * (
        -t.v1 * sin(phi) +
        2.0 * t.v2 * sin(2.0 * phi) -
        3.0 * t.v3 * sin(3.0 * phi) +
        4.0 * t.v4 * sin(4.0 * phi)
    );
    scatter_dihedral_forces(f, t.i, t.j, t.k, t.l, dE_dphi, g_norm, fg_g2, hg_g2, ax, ay, az, a2, bx, by, bz, b2);
}

__global__ void improper_kernel(
    int32_t batch_size, int32_t n_atoms, int32_t n_improper,
    const ImproperTerm* __restrict__ terms,
    const double* __restrict__ coords,
    double* __restrict__ forces,
    double* __restrict__ energies
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_improper || b >= batch_size) return;

    const ImproperTerm t = terms[tid];
    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    double* f = forces + static_cast<size_t>(b) * n_atoms * 3;

    double phi, g_norm, fg_g2, hg_g2, ax, ay, az, a2, bx, by, bz, b2;
    eval_dihedral_geom(c, t.i, t.j, t.k, t.l, phi, g_norm, fg_g2, hg_g2, ax, ay, az, a2, bx, by, bz, b2);

    double e = 0.5 * t.v2 * (1.0 - cos(2.0 * phi));
    atomicAdd(&energies[b * 12 + E_IMPROPER], e);

    double dE_dphi = t.v2 * sin(2.0 * phi);
    scatter_dihedral_forces(f, t.i, t.j, t.k, t.l, dE_dphi, g_norm, fg_g2, hg_g2, ax, ay, az, a2, bx, by, bz, b2);
}

__global__ void pair14_kernel(
    int32_t batch_size, int32_t n_atoms, int32_t n_pair14,
    const Pair14Term* __restrict__ pairs14,
    const NonbondAtom* __restrict__ atoms,
    const double* __restrict__ coords,
    int32_t use_vsgb,
    double* __restrict__ forces,
    double* __restrict__ energies
) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (tid >= n_pair14 || b >= batch_size) return;

    const Pair14Term p = pairs14[tid];
    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    double* f = forces + static_cast<size_t>(b) * n_atoms * 3;

    const NonbondAtom ai = atoms[p.i];
    const NonbondAtom aj = atoms[p.j];

    double dx = c[3 * p.i + 0] - c[3 * p.j + 0];
    double dy = c[3 * p.i + 1] - c[3 * p.j + 1];
    double dz = c[3 * p.i + 2] - c[3 * p.j + 2];
    double r2 = dx * dx + dy * dy + dz * dz;
    double inv_r2 = 1.0 / fmax(r2, 1e-12);
    double inv_r = sqrt(inv_r2);

    double sig = sqrt((ai.sigma * ai.vdw_scale) * (aj.sigma * aj.vdw_scale));
    double eps = sqrt(ai.epsilon * aj.epsilon);
    double sr2 = sig * sig * inv_r2;
    double sr6 = sr2 * sr2 * sr2;
    double sr12 = sr6 * sr6;

    double e_vdw = OPLS_14_VDW * 4.0 * eps * (sr12 - sr6);
    double f_vdw = OPLS_14_VDW * 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;

    double eps_in = 1.0;
    double e_el = OPLS_14_ELEC * (OPLS_COUL / eps_in) * ai.charge * aj.charge * inv_r;
    double f_el = e_el * inv_r2;

    atomicAdd(&energies[b * 12 + E_VDW14], e_vdw);
    atomicAdd(&energies[b * 12 + E_ELEC14], e_el);

    double fs = f_vdw + f_el;
    double fx = fs * dx, fy = fs * dy, fz = fs * dz;
    atomicAdd(&f[3 * p.i + 0], fx); atomicAdd(&f[3 * p.i + 1], fy); atomicAdd(&f[3 * p.i + 2], fz);
    atomicAdd(&f[3 * p.j + 0], -fx); atomicAdd(&f[3 * p.j + 1], -fy); atomicAdd(&f[3 * p.j + 2], -fz);
}

// Parallel all-pairs (or mobile-involved pairs) OPLS nonbonded kernel
__global__ void nonbond_kernel(
    int32_t batch_size, int32_t n_atoms,
    const NonbondAtom* __restrict__ atoms,
    const int32_t* __restrict__ excl_offsets,
    const int32_t* __restrict__ excl_atoms,
    const double* __restrict__ coords,
    const int32_t* __restrict__ mobile_mask, // optional [batch * n_atoms]; if non-null, skip fixed-fixed pairs
    int32_t use_vsgb,
    double nb_cutoff,
    double* __restrict__ forces,
    double* __restrict__ energies
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= n_atoms || b >= batch_size) return;

    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    double* f = forces + static_cast<size_t>(b) * n_atoms * 3;
    const int32_t* mob = mobile_mask ? (mobile_mask + static_cast<size_t>(b) * n_atoms) : nullptr;

    const NonbondAtom ai = atoms[i];
    double xi = c[3 * i + 0], yi = c[3 * i + 1], zi = c[3 * i + 2];
    double sig_i = ai.sigma * ai.vdw_scale;
    double eps_i = ai.epsilon;
    double qi = ai.charge;
    double vdi = ai.vd_eps_in;
    int32_t mi = mob ? mob[i] : 1;

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;
    double e_vdw_acc = 0.0, e_el_acc = 0.0;
    double cut2 = (nb_cutoff > 0.0) ? (nb_cutoff * nb_cutoff) : 1e30;

    // Full symmetric loop (each thread computes forces on atom i, half-energies for i != j)
    // Zero atomicAdd contention on forces!
    for (int32_t j = 0; j < n_atoms; ++j) {
        if (j == i) continue;
        int32_t mj = mob ? mob[j] : 1;
        if (!mi && !mj) continue;
        int32_t a_lo = (i < j) ? i : j; int32_t a_hi = (i < j) ? j : i;
        if (is_excluded(a_lo, a_hi, excl_offsets, excl_atoms)) continue;

        double dx = xi - c[3 * j + 0];
        double dy = yi - c[3 * j + 1];
        double dz = zi - c[3 * j + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > cut2) continue;

        const NonbondAtom aj = atoms[j];
        double inv_r2 = 1.0 / fmax(r2, 1e-12);
        double inv_r = sqrt(inv_r2);

        double sig = sqrt(sig_i * (aj.sigma * aj.vdw_scale));
        double eps = sqrt(eps_i * aj.epsilon);
        double sr2 = sig * sig * inv_r2;
        double sr6 = sr2 * sr2 * sr2;
        double sr12 = sr6 * sr6;

        double ev = 4.0 * eps * (sr12 - sr6);
        double fv = 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;

        double eps_in = use_vsgb ? sqrt(vdi * aj.vd_eps_in) : 1.0;
        double ee = (OPLS_COUL / eps_in) * qi * aj.charge * inv_r;
        double fe = ee * inv_r2;

        if (j > i) {
            e_vdw_acc += ev;
            e_el_acc += ee;
        }
        double fs = fv + fe;
        fx_acc += fs * dx;
        fy_acc += fs * dy;
        fz_acc += fs * dz;
    }

    if (mi) {
        atomicAdd(&f[3 * i + 0], fx_acc);
        atomicAdd(&f[3 * i + 1], fy_acc);
        atomicAdd(&f[3 * i + 2], fz_acc);
    }
    atomicAdd(&energies[b * 12 + E_VDW], e_vdw_acc);
    atomicAdd(&energies[b * 12 + E_ELEC], e_el_acc);
}

// ============================================================================
// VSGB 2.1 Variable-Dielectric Generalized Born (OBC2 + Variable Eps_in + ACE NP)
// Exact analytical forces including Born-radius chain rule!
// ============================================================================
constexpr double GB_OFFSET = 0.09; // 0.09 A dielectric offset (OBC2)
constexpr double OBC_ALPHA = 1.0;
constexpr double OBC_BETA  = 0.8;
constexpr double OBC_GAMMA = 4.85;
constexpr double WATER_PROBE = 1.4;

__global__ void vsgb_born_radii_kernel(
    int32_t batch_size, int32_t n_atoms,
    const NonbondAtom* __restrict__ atoms,
    const double* __restrict__ coords,
    double nb_cutoff,
    double* __restrict__ born_r,      // [batch * n_atoms]
    double* __restrict__ obc_chain    // [batch * n_atoms] d(alpha_i)/d(I_i)
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= n_atoms || b >= batch_size) return;

    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    double xi = c[3 * i + 0], yi = c[3 * i + 1], zi = c[3 * i + 2];
    double rho_i = fmax(atoms[i].gb_radius - GB_OFFSET, 0.5);
    double inv_rho_i = 1.0 / rho_i;
    double cut = (nb_cutoff > 0.0) ? nb_cutoff : 1e15;

    double I_sum = 0.0;
    for (int32_t j = 0; j < n_atoms; ++j) {
        if (j == i) continue;
        double dx = xi - c[3 * j + 0];
        double dy = yi - c[3 * j + 1];
        double dz = zi - c[3 * j + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        double r = sqrt(fmax(r2, 1e-12));
        if (r > cut) continue;

        double sj = fmax(atoms[j].gb_radius - GB_OFFSET, 0.5) * atoms[j].gb_scale;
        if (r + sj <= rho_i) continue;

        double L = fmax(rho_i, fabs(r - sj));
        double U = r + sj;
        double inv_L = 1.0 / L;
        double inv_U = 1.0 / U;
        double inv_L2 = inv_L * inv_L;
        double inv_U2 = inv_U * inv_U;
        double term = 0.5 * (inv_L - inv_U + 0.25 * (r - sj * sj / r) * (inv_U2 - inv_L2) + 0.5 * log(L * inv_U) / r);
        I_sum += term;
    }

    double psi = I_sum * rho_i;
    double psi2 = psi * psi;
    double psi3 = psi2 * psi;
    double arg = OBC_ALPHA * psi - OBC_BETA * psi2 + OBC_GAMMA * psi3;
    double th = tanh(arg);
    double inv_alpha = inv_rho_i - th / atoms[i].gb_radius;
    double alpha = 1.0 / fmax(inv_alpha, 1e-6);

    double sech2 = 1.0 - th * th;
    double darg_dpsi = OBC_ALPHA - 2.0 * OBC_BETA * psi + 3.0 * OBC_GAMMA * psi2;
    // d(alpha)/dI = alpha^2 * (rho_i / R_i) * sech^2(arg) * darg_dpsi
    double dalpha_dI = alpha * alpha * (rho_i / atoms[i].gb_radius) * sech2 * darg_dpsi;

    born_r[b * n_atoms + i] = alpha;
    obc_chain[b * n_atoms + i] = dalpha_dI;
}

__global__ void vsgb_energy_direct_force_kernel(
    int32_t batch_size, int32_t n_atoms,
    const NonbondAtom* __restrict__ atoms,
    const double* __restrict__ coords,
    const double* __restrict__ born_r,
    const int32_t* __restrict__ mobile_mask,
    double ext_dielectric,
    double np_gamma,
    double nb_cutoff,
    double* __restrict__ forces,
    double* __restrict__ dE_dalpha,   // [batch * n_atoms]
    double* __restrict__ energies
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= n_atoms || b >= batch_size) return;

    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    const double* br = born_r + static_cast<size_t>(b) * n_atoms;
    double* f = forces + static_cast<size_t>(b) * n_atoms * 3;
    const int32_t* mob = mobile_mask ? (mobile_mask + static_cast<size_t>(b) * n_atoms) : nullptr;

    const NonbondAtom ai = atoms[i];
    double xi = c[3 * i + 0], yi = c[3 * i + 1], zi = c[3 * i + 2];
    double qi = ai.charge;
    double bi = br[i];
    double vdi = ai.vd_eps_in;
    int32_t mi = mob ? mob[i] : 1;
    double cut2 = (nb_cutoff > 0.0) ? (nb_cutoff * nb_cutoff) : 1e30;

    // Self GB term (j = i): E_self = -0.5 * COUL * (1/eps_in - 1/eps_out) * q_i^2 / bi
    double pref_self = -0.5 * OPLS_COUL * (1.0 / vdi - 1.0 / ext_dielectric);
    double e_gb = pref_self * qi * qi / bi;
    double dE_dbi = -pref_self * qi * qi / (bi * bi);

    // ACE nonpolar solvation: E_np = gamma * 4*pi*(R_i + R_w)^2 * (R_i / bi)^6
    double Ri = ai.gb_radius;
    double r_ratio = Ri / bi;
    double r_ratio6 = r_ratio * r_ratio * r_ratio;
    r_ratio6 = r_ratio6 * r_ratio6;
    double e_np = np_gamma * 4.0 * PI_D * (Ri + WATER_PROBE) * (Ri + WATER_PROBE) * r_ratio6;
    dE_dbi += -6.0 * e_np / bi;

    double fx_acc = 0.0, fy_acc = 0.0, fz_acc = 0.0;

    for (int32_t j = 0; j < n_atoms; ++j) {
        if (j == i) continue;
        double dx = xi - c[3 * j + 0];
        double dy = yi - c[3 * j + 1];
        double dz = zi - c[3 * j + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > cut2) continue;

        const NonbondAtom aj = atoms[j];
        double qj = aj.charge;
        if (qi == 0.0 || qj == 0.0) continue;

        double bj = br[j];
        double bibj = bi * bj;
        double D = r2 / (4.0 * bibj);
        double expD = exp(-D);
        double fGB2 = r2 + bibj * expD;
        double fGB = sqrt(fGB2);
        double inv_fGB = 1.0 / fGB;
        double inv_fGB3 = inv_fGB * inv_fGB * inv_fGB;

        double eps_in = sqrt(vdi * aj.vd_eps_in);
        double pref = -OPLS_COUL * (1.0 / eps_in - 1.0 / ext_dielectric) * qi * qj;
        // Full pair energy is pref / fGB (since i<j counted once, symmetric sum has 0.5 factor)
        if (j > i) {
            e_gb += pref * inv_fGB;
        }
        // Direct derivative d(E_pair)/dr_i = pref * (-1/fGB^3) * (1 - 0.25*expD) * r_ij
        // Force F_i = -dE/dr_i = pref * inv_fGB3 * (1 - 0.25*expD) * r_ij
        double fs = pref * inv_fGB3 * (1.0 - 0.25 * expD);
        fx_acc += fs * dx;
        fy_acc += fs * dy;
        fz_acc += fs * dz;

        // Born radius derivative: d(E_pair)/d(bi) = pref * (-0.5 / fGB^3) * bj * expD * (1 + D)
        dE_dbi += -0.5 * pref * inv_fGB3 * bj * expD * (1.0 + D);
    }

    if (mi) {
        atomicAdd(&f[3 * i + 0], fx_acc);
        atomicAdd(&f[3 * i + 1], fy_acc);
        atomicAdd(&f[3 * i + 2], fz_acc);
    }
    dE_dalpha[b * n_atoms + i] = dE_dbi;
    atomicAdd(&energies[b * 12 + E_GB], e_gb);
    atomicAdd(&energies[b * 12 + E_NP], e_np);
}

__global__ void vsgb_born_chain_rule_kernel(
    int32_t batch_size, int32_t n_atoms,
    const NonbondAtom* __restrict__ atoms,
    const double* __restrict__ coords,
    const double* __restrict__ dE_dalpha,
    const double* __restrict__ obc_chain,
    const int32_t* __restrict__ mobile_mask,
    double nb_cutoff,
    double* __restrict__ forces
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= n_atoms || b >= batch_size) return;

    const double* c = coords + static_cast<size_t>(b) * n_atoms * 3;
    double* f = forces + static_cast<size_t>(b) * n_atoms * 3;
    const int32_t* mob = mobile_mask ? (mobile_mask + static_cast<size_t>(b) * n_atoms) : nullptr;

    double xi = c[3 * i + 0], yi = c[3 * i + 1], zi = c[3 * i + 2];
    double rho_i = fmax(atoms[i].gb_radius - GB_OFFSET, 0.5);
    double w_i = dE_dalpha[b * n_atoms + i] * obc_chain[b * n_atoms + i]; // dE / dI_i
    double cut = (nb_cutoff > 0.0) ? nb_cutoff : 1e15;
    int32_t mi = mob ? mob[i] : 1;

    double fix = 0.0, fiy = 0.0, fiz = 0.0;
    for (int32_t j = 0; j < n_atoms; ++j) {
        if (j == i) continue;
        int32_t mj = mob ? mob[j] : 1;
        if (!mi && !mj) continue;

        double dx = xi - c[3 * j + 0];
        double dy = yi - c[3 * j + 1];
        double dz = zi - c[3 * j + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        double r = sqrt(fmax(r2, 1e-12));
        if (r > cut) continue;

        double sj = fmax(atoms[j].gb_radius - GB_OFFSET, 0.5) * atoms[j].gb_scale;
        if (r + sj <= rho_i) continue;

        double L = fmax(rho_i, fabs(r - sj));
        double U = r + sj;
        double inv_L = 1.0 / L;
        double inv_U = 1.0 / U;
        double inv_L2 = inv_L * inv_L;
        double inv_U2 = inv_U * inv_U;
        double inv_L3 = inv_L2 * inv_L;
        double inv_U3 = inv_U2 * inv_U;
        double inv_r = 1.0 / r;
        double inv_r2 = inv_r * inv_r;

        // Exact derivative d(H_ij)/dr:
        // H = 0.5*(1/L - 1/U + 0.25*(r - sj^2/r)*(1/U^2 - 1/L^2) + 0.5*ln(L/U)/r)
        // dU/dr = 1; dL/dr = 0 if rho_i > |r-sj|, else sign(r-sj)
        double dL_dr = 0.0;
        if (fabs(r - sj) > rho_i) {
            dL_dr = (r >= sj) ? 1.0 : -1.0;
        }
        double a = r - sj * sj * inv_r;
        double da_dr = 1.0 + sj * sj * inv_r2;

        double dH_dr = 0.5 * (
            -dL_dr * inv_L2 + inv_U2
            + 0.25 * da_dr * (inv_U2 - inv_L2)
            + 0.25 * a * (-2.0 * inv_U3 + 2.0 * dL_dr * inv_L3)
            + 0.5 * ((dL_dr * inv_L - inv_U) * inv_r - log(L * inv_U) * inv_r2)
        );

        // Force on i from dE/dI_i * dI_i/dr_i = -w_i * dH_dr * (r_i - r_j)/r
        double fs = -w_i * dH_dr * inv_r;
        double dfx = fs * dx, dfy = fs * dy, dfz = fs * dz;
        fix += dfx; fiy += dfy; fiz += dfz;
        if (mj) {
            atomicAdd(&f[3 * j + 0], -dfx);
            atomicAdd(&f[3 * j + 1], -dfy);
            atomicAdd(&f[3 * j + 2], -dfz);
        }
    }
    if (mi) {
        atomicAdd(&f[3 * i + 0], fix);
        atomicAdd(&f[3 * i + 1], fiy);
        atomicAdd(&f[3 * i + 2], fiz);
    }
}

__global__ void restraint_kernel(
    int32_t batch_size, int32_t n_atoms,
    const double* __restrict__ coords,
    const double* __restrict__ ref_coords,
    const int32_t* __restrict__ restr_mask,
    double restraint_k,
    double* __restrict__ forces,
    double* __restrict__ energies
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (i >= n_atoms || b >= batch_size) return;
    if (restr_mask && !restr_mask[i]) return;

    size_t off = static_cast<size_t>(b) * n_atoms * 3 + 3 * i;
    double dx = coords[off + 0] - ref_coords[off + 0];
    double dy = coords[off + 1] - ref_coords[off + 1];
    double dz = coords[off + 2] - ref_coords[off + 2];
    double e = restraint_k * (dx * dx + dy * dy + dz * dz);
    atomicAdd(&energies[b * 12 + E_RESTR], e);
    atomicAdd(&forces[off + 0], -2.0 * restraint_k * dx);
    atomicAdd(&forces[off + 1], -2.0 * restraint_k * dy);
    atomicAdd(&forces[off + 2], -2.0 * restraint_k * dz);
}

// Device bundle for reuse inside batched minimizer
struct DeviceFF {
    int32_t n_atoms, n_stretch, n_bend, n_torsion, n_improper, n_pair14, n_excl_total;
    NonbondAtom* d_atoms = nullptr;
    StretchTerm* d_stretches = nullptr;
    BendTerm* d_bends = nullptr;
    TorsionTerm* d_torsions = nullptr;
    ImproperTerm* d_impropers = nullptr;
    Pair14Term* d_pairs14 = nullptr;
    int32_t* d_excl_offsets = nullptr;
    int32_t* d_excl_atoms = nullptr;

    void upload(const ForceFieldData& ff) {
        n_atoms = ff.n_atoms; n_stretch = ff.n_stretch; n_bend = ff.n_bend;
        n_torsion = ff.n_torsion; n_improper = ff.n_improper;
        n_pair14 = ff.n_pair14; n_excl_total = ff.n_excl_total;

        cudaMalloc(&d_atoms, sizeof(NonbondAtom) * n_atoms);
        cudaMemcpy(d_atoms, ff.atoms, sizeof(NonbondAtom) * n_atoms, cudaMemcpyHostToDevice);
        if (n_stretch > 0) {
            cudaMalloc(&d_stretches, sizeof(StretchTerm) * n_stretch);
            cudaMemcpy(d_stretches, ff.stretches, sizeof(StretchTerm) * n_stretch, cudaMemcpyHostToDevice);
        }
        if (n_bend > 0) {
            cudaMalloc(&d_bends, sizeof(BendTerm) * n_bend);
            cudaMemcpy(d_bends, ff.bends, sizeof(BendTerm) * n_bend, cudaMemcpyHostToDevice);
        }
        if (n_torsion > 0) {
            cudaMalloc(&d_torsions, sizeof(TorsionTerm) * n_torsion);
            cudaMemcpy(d_torsions, ff.torsions, sizeof(TorsionTerm) * n_torsion, cudaMemcpyHostToDevice);
        }
        if (n_improper > 0) {
            cudaMalloc(&d_impropers, sizeof(ImproperTerm) * n_improper);
            cudaMemcpy(d_impropers, ff.impropers, sizeof(ImproperTerm) * n_improper, cudaMemcpyHostToDevice);
        }
        if (n_pair14 > 0) {
            cudaMalloc(&d_pairs14, sizeof(Pair14Term) * n_pair14);
            cudaMemcpy(d_pairs14, ff.pairs14, sizeof(Pair14Term) * n_pair14, cudaMemcpyHostToDevice);
        }
        cudaMalloc(&d_excl_offsets, sizeof(int32_t) * (n_atoms + 1));
        cudaMemcpy(d_excl_offsets, ff.excl_offsets, sizeof(int32_t) * (n_atoms + 1), cudaMemcpyHostToDevice);
        if (n_excl_total > 0) {
            cudaMalloc(&d_excl_atoms, sizeof(int32_t) * n_excl_total);
            cudaMemcpy(d_excl_atoms, ff.excl_atoms, sizeof(int32_t) * n_excl_total, cudaMemcpyHostToDevice);
        }
    }

    void free_all() {
        cudaFree(d_atoms); cudaFree(d_stretches); cudaFree(d_bends);
        cudaFree(d_torsions); cudaFree(d_impropers); cudaFree(d_pairs14);
        cudaFree(d_excl_offsets); cudaFree(d_excl_atoms);
    }
};

static void launch_eval_batch(
    const DeviceFF& dff,
    int32_t batch_size,
    const double* d_coords,
    const int32_t* d_mobile_mask,
    const double* d_ref_coords,
    const int32_t* d_restr_mask,
    int32_t use_vsgb,
    double ext_dielectric,
    double np_gamma,
    double nb_cutoff,
    double restraint_k,
    double* d_forces,
    double* d_energies,
    double* d_born_r,
    double* d_obc_chain,
    double* d_dE_dalpha
) {
    cudaMemset(d_forces, 0, sizeof(double) * static_cast<size_t>(batch_size) * dff.n_atoms * 3);
    cudaMemset(d_energies, 0, sizeof(double) * static_cast<size_t>(batch_size) * 12);

    const int TPB = 128;
    if (dff.n_stretch > 0) {
        dim3 grid((dff.n_stretch + TPB - 1) / TPB, batch_size);
        stretch_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.n_stretch, dff.d_stretches, d_coords, d_forces, d_energies);
    }
    if (dff.n_bend > 0) {
        dim3 grid((dff.n_bend + TPB - 1) / TPB, batch_size);
        bend_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.n_bend, dff.d_bends, d_coords, d_forces, d_energies);
    }
    if (dff.n_torsion > 0) {
        dim3 grid((dff.n_torsion + TPB - 1) / TPB, batch_size);
        torsion_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.n_torsion, dff.d_torsions, d_coords, d_forces, d_energies);
    }
    if (dff.n_improper > 0) {
        dim3 grid((dff.n_improper + TPB - 1) / TPB, batch_size);
        improper_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.n_improper, dff.d_impropers, d_coords, d_forces, d_energies);
    }
    if (dff.n_pair14 > 0) {
        dim3 grid((dff.n_pair14 + TPB - 1) / TPB, batch_size);
        pair14_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.n_pair14, dff.d_pairs14, dff.d_atoms, d_coords, use_vsgb, d_forces, d_energies);
    }
    {
        dim3 grid((dff.n_atoms + TPB - 1) / TPB, batch_size);
        nonbond_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.d_atoms, dff.d_excl_offsets, dff.d_excl_atoms, d_coords, d_mobile_mask, use_vsgb, nb_cutoff, d_forces, d_energies);
    }
    if (use_vsgb) {
        dim3 grid((dff.n_atoms + TPB - 1) / TPB, batch_size);
        vsgb_born_radii_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.d_atoms, d_coords, nb_cutoff, d_born_r, d_obc_chain);
        vsgb_energy_direct_force_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.d_atoms, d_coords, d_born_r, d_mobile_mask, ext_dielectric, np_gamma, nb_cutoff, d_forces, d_dE_dalpha, d_energies);
        vsgb_born_chain_rule_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, dff.d_atoms, d_coords, d_dE_dalpha, d_obc_chain, d_mobile_mask, nb_cutoff, d_forces);
    }
    if (restraint_k > 0.0 && d_ref_coords != nullptr) {
        dim3 grid((dff.n_atoms + TPB - 1) / TPB, batch_size);
        restraint_kernel<<<grid, TPB>>>(batch_size, dff.n_atoms, d_coords, d_ref_coords, d_restr_mask, restraint_k, d_forces, d_energies);
    }
}

static void unpack_energy(const double* raw, EnergyBreakdown* out) {
    out->stretch = raw[E_STRETCH];
    out->bend = raw[E_BEND];
    out->torsion = raw[E_TORSION];
    out->improper = raw[E_IMPROPER];
    out->vdw14 = raw[E_VDW14];
    out->elec14 = raw[E_ELEC14];
    out->vdw = raw[E_VDW];
    out->elec = raw[E_ELEC];
    out->gb_solv = raw[E_GB];
    out->np_solv = raw[E_NP];
    out->restraint = raw[E_RESTR];
    out->total = out->stretch + out->bend + out->torsion + out->improper +
                 out->vdw14 + out->elec14 + out->vdw + out->elec +
                 out->gb_solv + out->np_solv + out->restraint;
}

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
) {
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;

    DeviceFF dff;
    dff.upload(ff);

    double *d_coords = nullptr, *d_forces = nullptr, *d_energies = nullptr;
    double *d_ref = nullptr, *d_born_r = nullptr, *d_obc_chain = nullptr, *d_dE_dalpha = nullptr;
    int32_t* d_restr_mask = nullptr;

    cudaMalloc(&d_coords, sizeof(double) * 3 * ff.n_atoms);
    cudaMalloc(&d_forces, sizeof(double) * 3 * ff.n_atoms);
    cudaMalloc(&d_energies, sizeof(double) * 12);
    cudaMemcpy(d_coords, h_coords, sizeof(double) * 3 * ff.n_atoms, cudaMemcpyHostToDevice);

    if (use_vsgb) {
        cudaMalloc(&d_born_r, sizeof(double) * ff.n_atoms);
        cudaMalloc(&d_obc_chain, sizeof(double) * ff.n_atoms);
        cudaMalloc(&d_dE_dalpha, sizeof(double) * ff.n_atoms);
    }
    if (restraint_k > 0.0 && h_ref_coords) {
        cudaMalloc(&d_ref, sizeof(double) * 3 * ff.n_atoms);
        cudaMemcpy(d_ref, h_ref_coords, sizeof(double) * 3 * ff.n_atoms, cudaMemcpyHostToDevice);
        if (h_restr_mask) {
            cudaMalloc(&d_restr_mask, sizeof(int32_t) * ff.n_atoms);
            cudaMemcpy(d_restr_mask, h_restr_mask, sizeof(int32_t) * ff.n_atoms, cudaMemcpyHostToDevice);
        }
    }

    launch_eval_batch(dff, 1, d_coords, nullptr, d_ref, d_restr_mask,
                      use_vsgb, ext_dielectric, np_gamma, nb_cutoff, restraint_k,
                      d_forces, d_energies, d_born_r, d_obc_chain, d_dE_dalpha);
    cudaError_t err = cudaDeviceSynchronize();

    double h_raw[12];
    cudaMemcpy(h_raw, d_energies, sizeof(double) * 12, cudaMemcpyDeviceToHost);
    unpack_energy(h_raw, h_energy);
    if (h_forces) {
        cudaMemcpy(h_forces, d_forces, sizeof(double) * 3 * ff.n_atoms, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_coords); cudaFree(d_forces); cudaFree(d_energies);
    cudaFree(d_ref); cudaFree(d_restr_mask);
    cudaFree(d_born_r); cudaFree(d_obc_chain); cudaFree(d_dE_dalpha);
    dff.free_all();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

// ============================================================================
// Batched GPU L-BFGS Minimizer (active-site / PPREP)
// Evaluates all B complexes in parallel on GPU each iteration!
// ============================================================================
int minimize_batch_gpu(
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
    const int32_t D = 3 * N;
    const int32_t B = batch_size;
    const int32_t M = (cfg.lbfgs_m > 0) ? cfg.lbfgs_m : 8;

    DeviceFF dff;
    dff.upload(ff);

    double *d_coords = nullptr, *d_forces = nullptr, *d_energies = nullptr;
    double *d_ref = nullptr, *d_born_r = nullptr, *d_obc_chain = nullptr, *d_dE_dalpha = nullptr;
    int32_t *d_mobile = nullptr, *d_heavy = nullptr;

    size_t batch_coord_bytes = sizeof(double) * static_cast<size_t>(B) * D;
    cudaMalloc(&d_coords, batch_coord_bytes);
    cudaMalloc(&d_forces, batch_coord_bytes);
    cudaMalloc(&d_energies, sizeof(double) * static_cast<size_t>(B) * 12);
    if (h_mobile_batch) {
        cudaMalloc(&d_mobile, sizeof(int32_t) * static_cast<size_t>(B) * N);
        cudaMemcpy(d_mobile, h_mobile_batch, sizeof(int32_t) * static_cast<size_t>(B) * N, cudaMemcpyHostToDevice);
    }
    if (cfg.restraint_k > 0.0 && h_ref_batch) {
        cudaMalloc(&d_ref, batch_coord_bytes);
        cudaMemcpy(d_ref, h_ref_batch, batch_coord_bytes, cudaMemcpyHostToDevice);
    }
    if (h_heavy_mask) {
        cudaMalloc(&d_heavy, sizeof(int32_t) * N);
        cudaMemcpy(d_heavy, h_heavy_mask, sizeof(int32_t) * N, cudaMemcpyHostToDevice);
    }
    if (cfg.use_vsgb) {
        cudaMalloc(&d_born_r, sizeof(double) * static_cast<size_t>(B) * N);
        cudaMalloc(&d_obc_chain, sizeof(double) * static_cast<size_t>(B) * N);
        cudaMalloc(&d_dE_dalpha, sizeof(double) * static_cast<size_t>(B) * N);
    }

    // Host-side L-BFGS orchestration across B complexes (GPU executes all energy+force evaluations in batched launches)
    std::vector<double> x(static_cast<size_t>(B) * D);
    std::memcpy(x.data(), h_coords_batch, batch_coord_bytes);
    std::vector<double> x_init = x;
    std::vector<double> x_trial(static_cast<size_t>(B) * D);
    std::vector<double> g(static_cast<size_t>(B) * D);
    std::vector<double> g_trial(static_cast<size_t>(B) * D);
    std::vector<double> dir(static_cast<size_t>(B) * D);
    std::vector<double> raw_e(static_cast<size_t>(B) * 12);
    std::vector<double> cur_E(B, 0.0), trial_E(B, 0.0);
    std::vector<bool> done(B, false);

    // Per-complex L-BFGS history
    std::vector<std::vector<std::vector<double>>> s_hist(B, std::vector<std::vector<double>>(M));
    std::vector<std::vector<std::vector<double>>> y_hist(B, std::vector<std::vector<double>>(M));
    std::vector<std::vector<double>> rho_hist(B, std::vector<double>(M, 0.0));
    std::vector<int32_t> hist_len(B, 0);
    std::vector<int32_t> hist_pos(B, 0);

    auto eval_all = [&](const std::vector<double>& coords_in, std::vector<double>& grad_out, std::vector<double>& E_out, std::vector<double>& raw_out) {
        cudaMemcpy(d_coords, coords_in.data(), batch_coord_bytes, cudaMemcpyHostToDevice);
        launch_eval_batch(dff, B, d_coords, d_mobile, d_ref, d_heavy,
                          cfg.use_vsgb, cfg.ext_dielectric, cfg.np_gamma, cfg.nb_cutoff, cfg.restraint_k,
                          d_forces, d_energies, d_born_r, d_obc_chain, d_dE_dalpha);
        cudaDeviceSynchronize();
        cudaMemcpy(grad_out.data(), d_forces, batch_coord_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(raw_out.data(), d_energies, sizeof(double) * static_cast<size_t>(B) * 12, cudaMemcpyDeviceToHost);
        for (int32_t b = 0; b < B; ++b) {
            EnergyBreakdown eb;
            unpack_energy(&raw_out[b * 12], &eb);
            E_out[b] = eb.total;
            const int32_t* mob = h_mobile_batch ? (h_mobile_batch + static_cast<size_t>(b) * N) : nullptr;
            double* gb = &grad_out[static_cast<size_t>(b) * D];
            for (int32_t i = 0; i < N; ++i) {
                if (mob && !mob[i]) {
                    gb[3 * i + 0] = 0.0; gb[3 * i + 1] = 0.0; gb[3 * i + 2] = 0.0;
                } else {
                    // Convert force F = -grad into gradient grad = -F
                    gb[3 * i + 0] = -gb[3 * i + 0];
                    gb[3 * i + 1] = -gb[3 * i + 1];
                    gb[3 * i + 2] = -gb[3 * i + 2];
                }
            }
        }
    };

    eval_all(x, g, cur_E, raw_e);
    std::vector<double> best_raw_e = raw_e;

    for (int32_t iter = 0; iter < cfg.max_iters; ++iter) {
        bool any_active = false;
        for (int32_t b = 0; b < B; ++b) {
            if (done[b]) continue;
            const double* gb = &g[static_cast<size_t>(b) * D];
            double g2 = 0.0;
            int32_t n_mob = 0;
            const int32_t* mob = h_mobile_batch ? (h_mobile_batch + static_cast<size_t>(b) * N) : nullptr;
            for (int32_t i = 0; i < N; ++i) {
                if (!mob || mob[i]) {
                    n_mob++;
                    g2 += gb[3 * i + 0] * gb[3 * i + 0] + gb[3 * i + 1] * gb[3 * i + 1] + gb[3 * i + 2] * gb[3 * i + 2];
                }
            }
            double rms_g = (n_mob > 0) ? std::sqrt(g2 / (3.0 * n_mob)) : 0.0;
            if (rms_g < cfg.grad_tol) {
                done[b] = true;
                continue;
            }
            any_active = true;

            // L-BFGS two-loop recursion for complex b
            double* db = &dir[static_cast<size_t>(b) * D];
            std::vector<double> q(gb, gb + D);
            int32_t k = hist_len[b];
            std::vector<double> alpha_l(M, 0.0);
            for (int32_t idx = k - 1; idx >= 0; --idx) {
                int32_t slot = (hist_pos[b] - k + idx + M * 1000) % M;
                double dot = 0.0;
                const auto& sv = s_hist[b][slot];
                const auto& yv = y_hist[b][slot];
                for (int32_t d = 0; d < D; ++d) dot += sv[d] * q[d];
                alpha_l[idx] = rho_hist[b][slot] * dot;
                for (int32_t d = 0; d < D; ++d) q[d] -= alpha_l[idx] * yv[d];
            }
            double gamma = 1.0;
            if (k > 0) {
                int32_t last = (hist_pos[b] - 1 + M) % M;
                double sy = 0.0, yy = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    sy += s_hist[b][last][d] * y_hist[b][last][d];
                    yy += y_hist[b][last][d] * y_hist[b][last][d];
                }
                if (yy > 1e-20 && sy > 1e-20) gamma = sy / yy;
            } else {
                // Safe initial step scale
                double gnorm = std::sqrt(g2);
                gamma = (gnorm > 1.0) ? (0.05 / gnorm) : 0.05;
            }
            for (int32_t d = 0; d < D; ++d) db[d] = gamma * q[d];
            for (int32_t idx = 0; idx < k; ++idx) {
                int32_t slot = (hist_pos[b] - k + idx + M * 1000) % M;
                double dot = 0.0;
                const auto& sv = s_hist[b][slot];
                const auto& yv = y_hist[b][slot];
                for (int32_t d = 0; d < D; ++d) dot += yv[d] * db[d];
                double beta = rho_hist[b][slot] * dot;
                for (int32_t d = 0; d < D; ++d) db[d] += sv[d] * (alpha_l[idx] - beta);
            }
            // Descent direction is -db; cap maximum per-atom displacement to 0.25 A for stability
            double max_disp = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                db[d] = -db[d];
                max_disp = std::max(max_disp, std::fabs(db[d]));
            }
            double dg = 0.0;
            for (int32_t d = 0; d < D; ++d) dg += db[d] * gb[d];
            if (dg >= 0.0) {
                // Reset to steepest descent
                hist_len[b] = 0;
                double gnorm = std::sqrt(g2);
                double sc = (gnorm > 1e-12) ? (0.05 / gnorm) : 0.0;
                for (int32_t d = 0; d < D; ++d) db[d] = -sc * gb[d];
                max_disp = 0.05;
            }
            if (max_disp > 0.25) {
                double sc = 0.25 / max_disp;
                for (int32_t d = 0; d < D; ++d) db[d] *= sc;
            }
        }
        if (!any_active) break;

        // Batched backtracking line search across all B complexes
        std::vector<double> step(B, 1.0);
        std::vector<bool> accepted(B, false);
        for (int32_t b = 0; b < B; ++b) if (done[b]) accepted[b] = true;

        std::vector<double> trial_raw_e(static_cast<size_t>(B) * 12);
        for (int32_t ls = 0; ls < 8; ++ls) {
            bool any_pending = false;
            for (int32_t b = 0; b < B; ++b) {
                if (accepted[b]) {
                    std::memcpy(&x_trial[static_cast<size_t>(b) * D], &x[static_cast<size_t>(b) * D], sizeof(double) * D);
                    continue;
                }
                any_pending = true;
                double st = step[b];
                const double* xb = &x[static_cast<size_t>(b) * D];
                const double* db = &dir[static_cast<size_t>(b) * D];
                double* xtb = &x_trial[static_cast<size_t>(b) * D];
                for (int32_t d = 0; d < D; ++d) xtb[d] = xb[d] + st * db[d];
            }
            if (!any_pending) break;

            eval_all(x_trial, g_trial, trial_E, trial_raw_e);

            for (int32_t b = 0; b < B; ++b) {
                if (accepted[b]) continue;
                // Armijo condition
                double dg = 0.0;
                const double* gb = &g[static_cast<size_t>(b) * D];
                const double* db = &dir[static_cast<size_t>(b) * D];
                for (int32_t d = 0; d < D; ++d) dg += gb[d] * db[d];
                if (std::isfinite(trial_E[b]) && trial_E[b] <= cur_E[b] + 1e-4 * step[b] * dg) {
                    // Check PPREP heavy-atom RMSD limit if enabled
                    bool rmsd_exceeded = false;
                    if (cfg.rmsd_limit > 0.0 && h_heavy_mask) {
                        double sum2 = 0.0;
                        int32_t nh = 0;
                        const double* x0 = &x_init[static_cast<size_t>(b) * D];
                        const double* xtb = &x_trial[static_cast<size_t>(b) * D];
                        for (int32_t i = 0; i < N; ++i) {
                            if (h_heavy_mask[i]) {
                                nh++;
                                double dx = xtb[3 * i + 0] - x0[3 * i + 0];
                                double dy = xtb[3 * i + 1] - x0[3 * i + 1];
                                double dz = xtb[3 * i + 2] - x0[3 * i + 2];
                                sum2 += dx * dx + dy * dy + dz * dz;
                            }
                        }
                        if (nh > 0 && std::sqrt(sum2 / nh) >= cfg.rmsd_limit) {
                            rmsd_exceeded = true;
                        }
                    }

                    // Update L-BFGS history
                    int32_t slot = hist_pos[b] % M;
                    s_hist[b][slot].resize(D);
                    y_hist[b][slot].resize(D);
                    double sy = 0.0;
                    const double* xb = &x[static_cast<size_t>(b) * D];
                    const double* xtb = &x_trial[static_cast<size_t>(b) * D];
                    const double* gtb = &g_trial[static_cast<size_t>(b) * D];
                    for (int32_t d = 0; d < D; ++d) {
                        double sd = xtb[d] - xb[d];
                        double yd = gtb[d] - gb[d];
                        s_hist[b][slot][d] = sd;
                        y_hist[b][slot][d] = yd;
                        sy += sd * yd;
                    }
                    if (sy > 1e-18) {
                        rho_hist[b][slot] = 1.0 / sy;
                        hist_pos[b] = (hist_pos[b] + 1) % M;
                        if (hist_len[b] < M) hist_len[b]++;
                    }

                    std::memcpy(&x[static_cast<size_t>(b) * D], xtb, sizeof(double) * D);
                    std::memcpy(&g[static_cast<size_t>(b) * D], gtb, sizeof(double) * D);
                    cur_E[b] = trial_E[b];
                    std::memcpy(&best_raw_e[b * 12], &trial_raw_e[b * 12], sizeof(double) * 12);
                    accepted[b] = true;
                    if (rmsd_exceeded) done[b] = true;
                } else {
                    step[b] *= 0.35;
                }
            }
        }
        for (int32_t b = 0; b < B; ++b) {
            if (!accepted[b]) {
                // Line search could not improve further
                if (hist_len[b] > 0) hist_len[b] = 0;
                else done[b] = true;
            }
        }
    }

    // Final full-energy evaluation (including fixed-fixed background so Prime_Energy is total complex energy!)
    cudaMemcpy(d_coords, x.data(), batch_coord_bytes, cudaMemcpyHostToDevice);
    launch_eval_batch(dff, B, d_coords, nullptr, d_ref, d_heavy,
                      cfg.use_vsgb, cfg.ext_dielectric, cfg.np_gamma, cfg.nb_cutoff, cfg.restraint_k,
                      d_forces, d_energies, d_born_r, d_obc_chain, d_dE_dalpha);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(best_raw_e.data(), d_energies, sizeof(double) * static_cast<size_t>(B) * 12, cudaMemcpyDeviceToHost);

    std::memcpy(h_coords_batch, x.data(), batch_coord_bytes);
    for (int32_t b = 0; b < B; ++b) {
        unpack_energy(&best_raw_e[b * 12], &h_energies_out[b]);
    }

    cudaFree(d_coords); cudaFree(d_forces); cudaFree(d_energies);
    cudaFree(d_mobile); cudaFree(d_ref); cudaFree(d_heavy);
    cudaFree(d_born_r); cudaFree(d_obc_chain); cudaFree(d_dE_dalpha);
    dff.free_all();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

} // namespace cuda_ifd
