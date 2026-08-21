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

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp::sharded_backend {

namespace shx = cuda::experimental::sharded;
using cuda::experimental::places::place_group;

namespace {

// One place group for the process (the resource scope: green-context stream
// pools + per-domain memory pools). Deliberately never destroyed: teardown
// order versus CUDA runtime shutdown is the owner's problem, and libcuopt has
// no shutdown hook; the pools' lifetime is the process.
place_group* group_singleton()
{
  static place_group* g = [] () -> place_group* {
    try {
      auto tmp = new place_group(place_group::by_locality_domains());
      if (tmp->size() < 2) {
        delete tmp;
        return nullptr;
      }
      return tmp;
    } catch (...) {
      return nullptr;
    }
  }();
  return g;
}

bool env_enabled(const char* var)
{
  const char* e = std::getenv(var);
  return e != nullptr && e[0] == '1';
}

bool arm_enabled(const char* var)
{
  if (!env_enabled(var)) { return false; }
  const bool ok = group_singleton() != nullptr;
  if (!ok) {
    std::fprintf(stderr,
                 "[cuopt sharded backend] %s=1 but < 2 locality domains "
                 "available; backend disabled\n",
                 var);
  }
  return ok;
}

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
  // Fork/join events bridging the caller's stream and the shard streams.
  cudaEvent_t fork = nullptr;
  std::vector<cudaEvent_t> join;

  explicit matrix(shx::sharded_csr<double>&& a)
      : A(std::move(a))
  {
    cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
    join.resize(A.num_shards());
    for (auto& e : join) {
      cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    }
  }
  ~matrix()
  {
    cudaEventDestroy(fork);
    for (auto& e : join) {
      cudaEventDestroy(e);
    }
  }
};

void matrix_deleter::operator()(matrix* m) const noexcept
{
  delete m;
}

matrix_ptr adopt_csr(std::int64_t rows,
                     std::int64_t cols,
                     const int* d_offsets,
                     const int* d_colinds,
                     const double* d_values)
{
  if (!enabled()) { return nullptr; }
  auto& group = *group_singleton();
  return matrix_ptr(
    new matrix(shx::sharded_csr<double>::from_device(group, rows, cols, d_offsets, d_colinds, d_values)));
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
  auto& group = *group_singleton();

  auto y_view = make_row_view(m, d_y, 1);

  // Fork: shard streams wait on the caller's stream.
  cudaEventRecord(m.fork, stream);
  for (size_t i = 0; i < m.A.num_shards(); i++) {
    cudaStreamWaitEvent(m.A.shard(i).stream, m.fork, 0);
  }

  shx::spmv(group, m.A, d_x, y_view, alpha, beta);

  // Join: the caller's stream waits on every shard stream.
  for (size_t i = 0; i < m.A.num_shards(); i++) {
    cudaEventRecord(m.join[i], m.A.shard(i).stream);
    cudaStreamWaitEvent(stream, m.join[i], 0);
  }
}

void spmm(matrix& m,
          const double* d_B,
          double* d_C,
          std::int64_t n_cols,
          double alpha,
          double beta,
          cudaStream_t stream)
{
  auto& group = *group_singleton();

  auto c_view = make_row_view(m, d_C, n_cols);

  // Fork/join: same stream semantics as spmv (callers observe one SpMM on
  // `stream`). Event reuse across calls is safe: calls serialize on `stream`.
  cudaEventRecord(m.fork, stream);
  for (size_t i = 0; i < m.A.num_shards(); i++) {
    cudaStreamWaitEvent(m.A.shard(i).stream, m.fork, 0);
  }

  shx::spmm(group, m.A, d_B, c_view, n_cols, alpha, beta);

  for (size_t i = 0; i < m.A.num_shards(); i++) {
    cudaEventRecord(m.join[i], m.A.shard(i).stream);
    cudaStreamWaitEvent(stream, m.join[i], 0);
  }
}

}  // namespace cuopt::mathematical_optimization::pdlp::sharded_backend
