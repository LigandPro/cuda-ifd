#pragma once
#include <cstdint>

namespace cuda_ifd {

// Exact Schrodinger mmffld OPLS Coulomb constant (verified to 1e-12 kcal/mol)
constexpr double OPLS_COUL = 332.063762;
constexpr double OPLS_14_VDW = 0.5;
constexpr double OPLS_14_ELEC = 0.5;
constexpr double PI_D = 3.14159265358979323846;

struct StretchTerm {
    int32_t i, j;
    double k;   // kcal / (mol * A^2)
    double r0;  // A
};

struct BendTerm {
    int32_t i, j, k;
    double k_theta; // kcal / (mol * rad^2)
    double theta0;  // rad
};

struct TorsionTerm {
    int32_t i, j, k, l;
    double v1, v2, v3, v4; // kcal/mol
};

struct ImproperTerm {
    int32_t i, j, k, l;
    double v2; // kcal/mol
};

struct Pair14Term {
    int32_t i, j;
};

struct NonbondAtom {
    double sigma;      // A
    double epsilon;    // kcal/mol
    double charge;     // e
    double vdw_scale;  // 1.0 normal, <1.0 soft-vdW
    double gb_radius;  // intrinsic Born radius (A)
    double gb_scale;   // OBC/HCT descreening scale
    double vd_eps_in;  // VSGB 2.1 variable internal dielectric (1.0 - 4.0)
    int32_t is_mobile; // 1 = mobile, 0 = fixed
};

struct EnergyBreakdown {
    double total;
    double stretch;
    double bend;
    double torsion;
    double improper;
    double vdw14;
    double elec14;
    double vdw;
    double elec;
    double gb_solv;
    double np_solv;
    double restraint;
};

struct ForceFieldData {
    int32_t n_atoms;
    int32_t n_stretch;
    int32_t n_bend;
    int32_t n_torsion;
    int32_t n_improper;
    int32_t n_pair14;
    int32_t n_excl_total;

    const NonbondAtom* atoms;
    const StretchTerm* stretches;
    const BendTerm* bends;
    const TorsionTerm* torsions;
    const ImproperTerm* impropers;
    const Pair14Term* pairs14;
    const int32_t* excl_offsets; // len n_atoms + 1 (sorted CSR excl lists)
    const int32_t* excl_atoms;   // len n_excl_total
};

struct MinimizationConfig {
    int32_t max_iters;
    double grad_tol;         // kcal/(mol*A) RMS gradient stop
    double rmsd_limit;       // >0 for PPREP heavy-atom RMSD cap (e.g. 0.18 A), <=0 disabled
    double restraint_k;      // kcal/(mol*A^2) harmonic restraint
    int32_t use_vsgb;        // 1 = OPLS + VSGB 2.1, 0 = vacuum OPLS
    double ext_dielectric;   // 80.0
    double np_gamma;         // kcal/(mol*A^2) nonpolar surface tension (e.g. 0.00542)
    double nb_cutoff;        // A (<=0 = no cutoff)
    int32_t lbfgs_m;         // default 8
    int32_t device_id;       // CUDA GPU id (e.g. 3)
};

} // namespace cuda_ifd
