#include "cuda_ifd/sasa_flex.cuh"
#include "cuda_ifd/types.h"
#include <cuda_runtime.h>
#include <cmath>
#include <vector>

namespace cuda_ifd {

__global__ void shrake_rupley_sasa_kernel(
    int32_t n_atoms,
    const double* __restrict__ coords,
    const double* __restrict__ radii,
    const double* __restrict__ sphere_pts,
    int32_t n_pts,
    double probe_radius,
    double* __restrict__ sasa_out
) {
    int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;

    double xi = coords[3 * i + 0];
    double yi = coords[3 * i + 1];
    double zi = coords[3 * i + 2];
    double ri = radii[i] + probe_radius;
    if (radii[i] <= 0.0) {
        sasa_out[i] = 0.0;
        return;
    }

    int32_t exposed = 0;
    for (int32_t p = 0; p < n_pts; ++p) {
        double px = xi + ri * sphere_pts[3 * p + 0];
        double py = yi + ri * sphere_pts[3 * p + 1];
        double pz = zi + ri * sphere_pts[3 * p + 2];

        bool occluded = false;
        for (int32_t j = 0; j < n_atoms; ++j) {
            if (j == i) continue;
            double rj = radii[j] + probe_radius;
            double dx = px - coords[3 * j + 0];
            double dy = py - coords[3 * j + 1];
            double dz = pz - coords[3 * j + 2];
            if (dx * dx + dy * dy + dz * dz < rj * rj) {
                occluded = true;
                break;
            }
        }
        if (!occluded) exposed++;
    }

    sasa_out[i] = 4.0 * PI_D * ri * ri * (static_cast<double>(exposed) / static_cast<double>(n_pts));
}

__global__ void pairwise_rmsd_kernel(
    int32_t n_poses,
    int32_t n_atoms,
    const double* __restrict__ poses,
    double* __restrict__ rmsd_mat
) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t total = n_poses * n_poses;
    if (idx >= total) return;

    int32_t a = idx / n_poses;
    int32_t b = idx % n_poses;
    if (a == b) {
        rmsd_mat[idx] = 0.0;
        return;
    }
    if (a > b) return;

    const double* pa = poses + static_cast<size_t>(a) * n_atoms * 3;
    const double* pb = poses + static_cast<size_t>(b) * n_atoms * 3;
    double sum2 = 0.0;
    for (int32_t k = 0; k < n_atoms; ++k) {
        double dx = pa[3 * k + 0] - pb[3 * k + 0];
        double dy = pa[3 * k + 1] - pb[3 * k + 1];
        double dz = pa[3 * k + 2] - pb[3 * k + 2];
        sum2 += dx * dx + dy * dy + dz * dz;
    }
    double r = sqrt(sum2 / static_cast<double>(n_atoms));
    rmsd_mat[a * n_poses + b] = r;
    rmsd_mat[b * n_poses + a] = r;
}

int compute_sasa_gpu(
    int32_t n_atoms,
    const double* h_coords,
    const double* h_radii,
    double probe_radius,
    int32_t n_sphere_points,
    int32_t device_id,
    double* h_sasa_out
) {
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;
    if (n_sphere_points <= 0) n_sphere_points = 92;

    // Golden-spiral Fibonacci sphere points
    std::vector<double> h_pts(3 * n_sphere_points);
    const double golden_angle = PI_D * (3.0 - std::sqrt(5.0));
    for (int32_t i = 0; i < n_sphere_points; ++i) {
        double y = 1.0 - (2.0 * (i + 0.5)) / static_cast<double>(n_sphere_points);
        double rad = std::sqrt(std::max(0.0, 1.0 - y * y));
        double theta = golden_angle * i;
        h_pts[3 * i + 0] = std::cos(theta) * rad;
        h_pts[3 * i + 1] = y;
        h_pts[3 * i + 2] = std::sin(theta) * rad;
    }

    double *d_coords = nullptr, *d_radii = nullptr, *d_pts = nullptr, *d_out = nullptr;
    cudaMalloc(&d_coords, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&d_radii, sizeof(double) * n_atoms);
    cudaMalloc(&d_pts, sizeof(double) * 3 * n_sphere_points);
    cudaMalloc(&d_out, sizeof(double) * n_atoms);

    cudaMemcpy(d_coords, h_coords, sizeof(double) * 3 * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_radii, h_radii, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pts, h_pts.data(), sizeof(double) * 3 * n_sphere_points, cudaMemcpyHostToDevice);

    int threads = 128;
    int blocks = (n_atoms + threads - 1) / threads;
    shrake_rupley_sasa_kernel<<<blocks, threads>>>(n_atoms, d_coords, d_radii, d_pts, n_sphere_points, probe_radius, d_out);
    cudaError_t err = cudaDeviceSynchronize();

    cudaMemcpy(h_sasa_out, d_out, sizeof(double) * n_atoms, cudaMemcpyDeviceToHost);
    cudaFree(d_coords); cudaFree(d_radii); cudaFree(d_pts); cudaFree(d_out);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

int compute_pairwise_rmsd_gpu(
    int32_t n_poses,
    int32_t n_atoms,
    const double* h_poses,
    int32_t device_id,
    double* h_rmsd_matrix
) {
    if (cudaSetDevice(device_id) != cudaSuccess) return -1;
    double *d_poses = nullptr, *d_mat = nullptr;
    size_t pose_bytes = sizeof(double) * static_cast<size_t>(n_poses) * n_atoms * 3;
    size_t mat_bytes = sizeof(double) * static_cast<size_t>(n_poses) * n_poses;
    cudaMalloc(&d_poses, pose_bytes);
    cudaMalloc(&d_mat, mat_bytes);
    cudaMemcpy(d_poses, h_poses, pose_bytes, cudaMemcpyHostToDevice);

    int32_t total = n_poses * n_poses;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    pairwise_rmsd_kernel<<<blocks, threads>>>(n_poses, n_atoms, d_poses, d_mat);
    cudaError_t err = cudaDeviceSynchronize();

    cudaMemcpy(h_rmsd_matrix, d_mat, mat_bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_poses); cudaFree(d_mat);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

} // namespace cuda_ifd
