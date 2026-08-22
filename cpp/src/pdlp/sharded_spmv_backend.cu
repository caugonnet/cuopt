/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Implementation of the locality-domain sharded SpMV backend. This TU is the
// ONLY one compiled against the CCCL checkout providing the experimental
// sharded interface (see CMake: cuopt_sharded_backend object library with its
// own include directories); the rest of libcuopt keeps its pinned CCCL.

#include "sharded_spmv_backend.hpp"

#include <cuda/experimental/sharded.cuh>
#include <cuda/experimental/sharded_sparse.cuh>

#include <raft/core/handle.hpp>
#include <raft/core/resource/custom_resource.hpp>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp::sharded_backend {

namespace shx = cuda::experimental::sharded;
using cuda::experimental::places::place_group;

namespace {

// The place group (green-context stream pools + per-domain memory pools)
// lives in the solve's raft handle, in the same registry as the cublas/
// cusparse handles: the CUSTOM resource slot (raft::resource::
// get_custom_resource). raft's model is strictly per-handle resources --
// nothing is shared across handles, even on one device -- and this follows
// it: one group per adopting handle, created lazily at first adoption,
// shared by everything adopted from that handle (A and A_T), kept alive by
// each adopted matrix, destroyed with its last owner (inside main(), before
// CUDA runtime shutdown). No process-level state. The accepted cost, same
// as raft's own duplicated library handles: concurrent solves on one device
// would each build their own group (pool setup per solve, pools retained
// per group) -- acceptable for the env-gated arm, revisit with a shared
// scope only if concurrent same-device solves become a target.
struct group_slot {  // default-constructible: lives in the handle's CUSTOM slot
  std::mutex mutex;
  std::shared_ptr<place_group> group;
  bool probed = false;  // avoid re-probing after a failed construction
};

std::shared_ptr<place_group> group_for(const raft::handle_t& handle)
{
  auto* slot = raft::resource::get_custom_resource<group_slot>(handle);
  std::lock_guard<std::mutex> lock(slot->mutex);
  if (!slot->probed) {
    slot->probed = true;
    try {
      auto g = std::make_shared<place_group>(place_group::by_locality_domains());
      if (g->size() >= 2) { slot->group = std::move(g); }
    } catch (...) {
    }
    if (!slot->group) {
      static bool warned = false;
      if (!warned) {
        warned = true;
        std::fprintf(stderr,
                     "[cuopt sharded backend] < 2 locality domains available; "
                     "backend disabled\n");
      }
    }
  }
  return slot->group;
}

bool env_enabled(const char* var)
{
  const char* e = std::getenv(var);
  return e != nullptr && e[0] == '1';
}

// Env knob only; locality-domain availability is checked (and warned about)
// at adoption, where a handle is present.
bool arm_enabled(const char* var) { return env_enabled(var); }

}  // namespace

bool spmv_arm_enabled()
{
  static const bool on = arm_enabled("CUOPT_SHARDED_SPMV");
  return on;
}

bool spmm_arm_enabled()
{
  static const bool on = arm_enabled("CUOPT_SHARDED_SPMM");
  return on;
}

bool enabled() { return spmv_arm_enabled() || spmm_arm_enabled(); }

struct matrix {
  shx::sharded_csr<double> A;
  // Shared ownership of the group whose streams/pools the shards reference
  // (the sharded_csr does not own its group).
  std::shared_ptr<place_group> group;

  matrix(shx::sharded_csr<double>&& a, std::shared_ptr<place_group> g)
      : A(std::move(a)), group(std::move(g))
  {
  }
};

void matrix_deleter::operator()(matrix* m) const noexcept
{
  delete m;
}

matrix_ptr adopt_csr(const raft::handle_t& handle,
                     std::int64_t rows,
                     std::int64_t cols,
                     const int* d_offsets,
                     const int* d_colinds,
                     const double* d_values)
{
  if (!enabled()) { return nullptr; }
  auto group = group_for(handle);
  if (!group) { return nullptr; }
  auto csr = shx::sharded_csr<double>::from_device(*group, rows, cols, d_offsets, d_colinds, d_values);
  return matrix_ptr(new matrix(std::move(csr), std::move(group)));
}

namespace {

// Row-partitioned non-owning view over a caller-owned output: each shard's
// range is a plain offset into the existing allocation (placement stays the
// caller's — the feasibility cut changes no owners). n_cols = 1 for a vector,
// = the batch size for a row-major (ld = n_cols) dense matrix, where the row
// split is a contiguous split.
shx::sharded_array<double> make_row_view(const matrix& m, double* d, std::int64_t n_cols)
{
  std::vector<shx::shard<double>> shards;
  shards.reserve(m.A.num_shards());
  size_t off = 0;
  for (size_t i = 0; i < m.A.num_shards(); i++) {
    const auto& sh = m.A.shard(i);
    if (sh.rows == 0) { continue; }
    shx::shard<double> s;
    s.data          = d + static_cast<size_t>(sh.row_begin) * static_cast<size_t>(n_cols);
    s.size          = static_cast<size_t>(sh.rows) * static_cast<size_t>(n_cols);
    s.capacity      = s.size;
    s.global_offset = off;
    s.place         = sh.place;
    s.exec          = sh.exec;
    s.stream        = sh.stream;
    shards.push_back(s);
    off += s.size;
  }
  return shx::sharded_array<double>(std::move(shards));
}

}  // namespace

void spmv(matrix& m, const double* d_x, double* d_y, double alpha, double beta, cudaStream_t stream)
{
  auto& group = *m.group;

  auto y_view = make_row_view(m, d_y, 1);

  // Fork/join: ordering declarations on the container (pooled events inside
  // sharded_csr); callers observe one SpMV on `stream`.
  m.A.fork_from(stream);
  shx::spmv(group, m.A, d_x, y_view, alpha, beta);
  m.A.join_into(stream);
}

void spmm(matrix& m,
          const double* d_B,
          double* d_C,
          std::int64_t n_cols,
          double alpha,
          double beta,
          cudaStream_t stream)
{
  auto& group = *m.group;

  auto c_view = make_row_view(m, d_C, n_cols);

  // Fork/join: same stream semantics as spmv (callers observe one SpMM on
  // `stream`); calls serialize on `stream`.
  m.A.fork_from(stream);
  shx::spmm(group, m.A, d_B, c_view, n_cols, alpha, beta);
  m.A.join_into(stream);
}

}  // namespace cuopt::mathematical_optimization::pdlp::sharded_backend
