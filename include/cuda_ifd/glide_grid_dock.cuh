#pragma once
#include <cstdint>

namespace cuda_ifd {

struct GridSpec {
    float origin_x, origin_y, origin_z; // A
    float spacing;                      // A (e.g. 0.5)
    int32_t nx, ny, nz;
    float recep_vscale;                 // 0.5 soft, 0.7 ext-D/G, 1.0 hard
    float recep_ccut;                   // 0.25 (apply vscale only if |q| < ccut, or global)
    int32_t use_per_atom_scale;         // 1 for Extended Variant B MAESCALE
    float cv_cutoff;                    // clamp repulsion cap
};

struct ReceptorGridAtom {
    float x, y, z;
    float sigma;        // A
    float epsilon;      // kcal/mol
    float charge;       // e
    float atom_vscale;  // per-atom scale (for MAESCALE / VDW_SCALING)
    int32_t hbond_role; // 0=none, 1=donor_H, 2=acceptor, 3=both, 4=metal
    float lipo_weight;  // >0 for hydrophobic C/S/halogen atoms
    float hx, hy, hz;   // unit direction vector for directional H-bond (donor->H or base->acc)
};

struct LigandDockAtom {
    float x0, y0, z0;   // initial local coordinates (centered at COM)
    float sigma;
    float epsilon;
    float charge;
    float vdw_scale;    // 0.5 soft / 0.8 redock / 1.0 hard
    int32_t hbond_role; // 0=none, 1=donor_H, 2=acceptor, 3=both
    float lipo_weight;
    int32_t is_heavy;
};

struct RotatableBond {
    int32_t atom_a;     // bond start atom
    int32_t atom_b;     // bond end atom (axis u = normalize(r_b - r_a))
    int32_t mask_offset;// offset into mobile_atoms list rotated by this bond
    int32_t mask_len;   // number of atoms in rotating branch
};

struct DockConfig {
    float inner_cx, inner_cy, inner_cz; // INNERBOX center
    float inner_half_x, inner_half_y, inner_half_z; // INNERBOX half-widths (5.0 A for 10 A box)
    float lig_vscale;                   // 0.50 soft / 0.80 redock
    float lig_ccut;                     // 0.15
    float cv_cutoff;                    // 100.0 initial / 0.0 redock
    int32_t n_init_poses;               // e.g. 4096 (standard) or 8192 (expanded)
    int32_t n_refine_poses;             // e.g. 256 poses refined by torsion-space BFGS
    int32_t n_out_poses;                // 20 (initial) or 1 (redock)
    int32_t min_steps;                  // e.g. 80 gradient/L-BFGS steps on GPU
    float rmsd_dedup;                   // e.g. 0.5 A pose deduplication
    int32_t n_rotatable_penalty;        // rotatable bond count for Glide-SP penalty
    int32_t seed;
    int32_t device_id;
};

struct DockPoseScore {
    float gscore;       // r_i_glide_gscore
    float ecoul;        // r_i_glide_ecoul
    float evdw;         // r_i_glide_evdw
    float ehbond;       // H-bond reward
    float elipo;        // lipophilic reward
    float emetal;       // metal coordination
    float erotb;        // rotatable bond penalty
    float einternal;    // ligand internal clash/strain
    float emodel;       // Glide Emodel proxy for pose ranking
};

// Build batched 3D energy grids on GPU for batch_size receptors simultaneously
// Output h_grids: [batch_size * 6 * nx * ny * nz] (channels: vdw_rep_A, vdw_att_B, elec, hbd, hba, lipo)
int build_receptor_grids_gpu(
    int32_t batch_size,
    int32_t n_rec_atoms,
    const ReceptorGridAtom* h_rec_atoms_batch, // [batch_size * n_rec_atoms]
    const GridSpec* h_specs,                   // [batch_size]
    int32_t device_id,
    float* h_grids_out                         // [batch_size * 6 * nx * ny * nz]
);

// End-to-end GPU docking of 1 ligand into batch_size receptors simultaneously!
// Builds grids on GPU (kept in VRAM - zero grid PCIe roundtrip!), searches, refines in torsion space, scores & deduplicates!
int dock_ligand_batch_gpu(
    int32_t batch_size,
    int32_t n_rec_atoms,
    const ReceptorGridAtom* h_rec_atoms_batch, // [batch_size * n_rec_atoms]
    const GridSpec* h_specs,                   // [batch_size]
    int32_t n_lig_atoms,
    const LigandDockAtom* h_lig_atoms,
    int32_t n_rot_bonds,
    const RotatableBond* h_rot_bonds,
    const int32_t* h_rot_atom_lists,
    int32_t n_rot_atom_total,
    int32_t n_lig_excl_total,
    const int32_t* h_lig_excl_offsets,         // [n_lig_atoms + 1]
    const int32_t* h_lig_excl_atoms,           // [n_lig_excl_total]
    const DockConfig* h_cfgs,                  // [batch_size]
    double* h_out_coords,                      // [batch_size * max_out * n_lig_atoms * 3]
    DockPoseScore* h_out_scores,               // [batch_size * max_out]
    int32_t* h_out_counts                      // [batch_size]
);

} // namespace cuda_ifd
