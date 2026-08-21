/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

// Locality-domain sharded SpMV backend (feasibility study).
//
// Routes PDLP's FP64 SpMV calls through a row-partitioned CSR whose shards
// live in the GPU's locality domains and execute as one SM-confined cuSPARSE
// call per domain (CSR_ALG2), writing directly into the caller's buffers
// (row-partitioned views over the existing rmm allocations — no owner-struct
// changes). Mirrors the multi-GPU engine dispatch shape in
// pdhg_solver_t::compute_A_x / compute_At_y; unlike that engine, one device
// shares the address space, so there is no exchange step.
//
// The implementation TU (sharded_spmv_backend.cu) is compiled against the
// CCCL checkout providing <cuda/experimental/sharded.cuh> in isolation; this
// header exposes no types from it.
//
// Enable with CUOPT_SHARDED_SPMV=1 (requires >= 2 locality domains; degrades
// to disabled otherwise).

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>

namespace cuopt::mathematical_optimization::pdlp::sharded_backend {

// True when the backend is enabled (env knob + >= 2 locality domains and a
// healthy place-group construction; any failure degrades to false).
bool enabled();

struct matrix;
struct matrix_deleter {
  void operator()(matrix*) const noexcept;
};
using matrix_ptr = std::unique_ptr<matrix, matrix_deleter>;

// Adopt a device CSR at its CURRENT addresses (call after any in-place value
// scaling has produced the operator actually consumed; per-shard plans are
// built lazily on first spmv and remain valid under in-place value updates).
// SYNCHRONOUS. Returns nullptr when the backend is disabled.
matrix_ptr adopt_csr(std::int64_t rows,
                     std::int64_t cols,
                     const int* d_offsets,
                     const int* d_colinds,
                     const double* d_values);

// y = alpha * A * x + beta * y. One confined cuSPARSE call per
// locality-domain shard, each writing its disjoint row range of y in place.
// Enqueued behind `stream` and joined back into it (fork/join events), so
// callers observe the same stream semantics as one cusparseSpMV on `stream`.
void spmv(matrix& A,
          const double* d_x,
          double* d_y,
          double alpha,
          double beta,
          cudaStream_t stream);

}  // namespace cuopt::mathematical_optimization::pdlp::sharded_backend
