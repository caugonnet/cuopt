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
// Enable with CUOPT_SHARDED_SPMV=1 (non-batch SpMV arm) and/or
// CUOPT_SHARDED_SPMM=1 (batch-PDLP SpMM arm; gate-2b follow-up) — each arm is
// gated independently for clean A/Bs (requires >= 2 locality domains; degrades
// to disabled otherwise).

#include <raft/core/handle.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>

namespace cuopt::mathematical_optimization::pdlp::sharded_backend {

// True when ANY arm's env knob is set. Guards operator adoption; the
// locality-domain availability check happens at adopt_csr (which has the
// handle) and degrades to a null matrix -- so the call-site predicates
// (cusparse_view_t::has_sharded_*) still see one boolean.
bool enabled();
// Per-arm knobs, read ONCE at cusparse_view construction and cached there
// (cusparse_view_t::has_sharded_spmv/has_sharded_spmm are the call-site
// predicates) — not for per-call dispatch.
// Non-batch iteration SpMV arm (CUOPT_SHARDED_SPMV=1).
bool spmv_arm_enabled();
// Batch-PDLP iteration SpMM arm (CUOPT_SHARDED_SPMM=1).
bool spmm_arm_enabled();

struct matrix;
struct matrix_deleter {
  void operator()(matrix*) const noexcept;
};
using matrix_ptr = std::unique_ptr<matrix, matrix_deleter>;

// Adopt a device CSR at its CURRENT addresses (call after any in-place value
// scaling has produced the operator actually consumed; per-shard plans are
// built lazily on first spmv and remain valid under in-place value updates).
// SYNCHRONOUS. Returns nullptr when the backend is disabled or fewer than 2
// locality domains are available. The locality-domain place group lives in
// the handle's raft custom_resource slot -- per handle, like every other
// raft-managed resource (cublas/cusparse precedent), created lazily at first
// adoption and shared by everything adopted from that handle. Each adopted
// matrix also holds a reference, so the group is torn down with its last
// owner; no process-level state.
matrix_ptr adopt_csr(const raft::handle_t& handle,
                     std::int64_t rows,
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

// C = alpha * A * B + beta * C, batch-PDLP shape: B and C row-major with
// leading dimension n_cols (exactly cuOpt's batch_* dense descriptors,
// ld = batch size). One confined cuSPARSE SpMM (CSR_ALG3, deterministic) per
// locality-domain shard, each writing its disjoint row block of C in place
// (row block i of C is the contiguous range C + row_begin*n_cols — row-major
// makes the row split a contiguous split, no combine, B read whole from every
// domain: the measured plain-shared-operand configuration). Per-shard plans
// are cached per n_cols, so climber-count shrinks re-plan once per new size —
// the same cadence as cuOpt's own descriptor rebuilds. Same fork/join stream
// semantics as spmv.
void spmm(matrix& A,
          const double* d_B,
          double* d_C,
          std::int64_t n_cols,
          double alpha,
          double beta,
          cudaStream_t stream);

}  // namespace cuopt::mathematical_optimization::pdlp::sharded_backend
