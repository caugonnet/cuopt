/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PROTOTYPE — locality-sharded sparse-product shim.
 *
 * Drop-in replacement for the raft::sparse::detail::cusparsespmv/cusparsespmm
 * exec calls of the PDLP sources. Default behavior (and whenever the sharded
 * path cannot serve a call) is a plain forward to cuSPARSE — byte-identical
 * to the raft wrapper. When CUOPT_SHARDED_SPMV=1, FP64 CSR products are
 * instead executed as one SM-confined cuSPARSE call per GPU locality-domain
 * shard through the CCCL cudax sharded tier: the shim self-registers each
 * matrix lazily from its descriptor (zero-copy adoption of the pointers the
 * descriptor already holds; pointer/shape changes are detected per call and
 * trigger re-adoption), forks the per-shard work from the caller's stream and
 * joins it back, so stream semantics are exactly those of the single call it
 * replaces.
 *
 * This header is deliberately CCCL-free: only the shim's own translation unit
 * (sharded_shim.cu) sees the cudax sharded headers, so the RAPIDS CCCL pin
 * and the sharded tree never meet in one TU.
 *
 * Environment:
 *   CUOPT_SHARDED_SPMV=1   enable the sharded path (default off: pure forward)
 *   CUOPT_SHARDED_LOG=1    one line per matrix (re)adoption on stderr
 */

#pragma once

#include <cusparse.h>

#include <cuda_runtime.h>

namespace cuopt::sharded_shim {

bool enabled();

cusparseStatus_t spmv_f64(cusparseHandle_t handle,
                          cusparseOperation_t op_a,
                          const double* d_alpha,
                          cusparseSpMatDescr_t mat_a,
                          cusparseDnVecDescr_t vec_x,
                          const double* d_beta,
                          cusparseDnVecDescr_t vec_y,
                          cusparseSpMVAlg_t alg,
                          double* external_buffer,
                          cudaStream_t stream);

cusparseStatus_t spmm_f64(cusparseHandle_t handle,
                          cusparseOperation_t op_a,
                          cusparseOperation_t op_b,
                          const double* d_alpha,
                          cusparseSpMatDescr_t mat_a,
                          cusparseDnMatDescr_t mat_b,
                          const double* d_beta,
                          cusparseDnMatDescr_t mat_c,
                          cusparseSpMMAlg_t alg,
                          double* external_buffer,
                          cudaStream_t stream);

// Same signatures as the raft wrappers the PDLP sources call: FP64 routes
// through the shim, every other value type forwards to cuSPARSE unchanged.
template <typename T>
inline cusparseStatus_t spmv(cusparseHandle_t handle,
                             cusparseOperation_t op_a,
                             const T* alpha,
                             cusparseSpMatDescr_t mat_a,
                             cusparseDnVecDescr_t vec_x,
                             const T* beta,
                             cusparseDnVecDescr_t vec_y,
                             cusparseSpMVAlg_t alg,
                             T* external_buffer,
                             cudaStream_t stream)
{
  if constexpr (std::is_same_v<T, double>) {
    return spmv_f64(handle, op_a, alpha, mat_a, vec_x, beta, vec_y, alg, external_buffer, stream);
  } else {
    cusparseStatus_t st = cusparseSetStream(handle, stream);
    if (st != CUSPARSE_STATUS_SUCCESS) { return st; }
    constexpr cudaDataType dt = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_R_64F;
    return cusparseSpMV(handle, op_a, alpha, mat_a, vec_x, beta, vec_y, dt, alg, external_buffer);
  }
}

template <typename T>
inline cusparseStatus_t spmm(cusparseHandle_t handle,
                             cusparseOperation_t op_a,
                             cusparseOperation_t op_b,
                             const T* alpha,
                             cusparseSpMatDescr_t mat_a,
                             cusparseDnMatDescr_t mat_b,
                             const T* beta,
                             cusparseDnMatDescr_t mat_c,
                             cusparseSpMMAlg_t alg,
                             T* external_buffer,
                             cudaStream_t stream)
{
  if constexpr (std::is_same_v<T, double>) {
    return spmm_f64(handle, op_a, op_b, alpha, mat_a, mat_b, beta, mat_c, alg, external_buffer, stream);
  } else {
    cusparseStatus_t st = cusparseSetStream(handle, stream);
    if (st != CUSPARSE_STATUS_SUCCESS) { return st; }
    constexpr cudaDataType dt = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_R_64F;
    return cusparseSpMM(handle, op_a, op_b, alpha, mat_a, mat_b, beta, mat_c, dt, alg, external_buffer);
  }
}

}  // namespace cuopt::sharded_shim
