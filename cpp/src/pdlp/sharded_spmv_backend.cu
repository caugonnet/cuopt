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
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace cuopt::mathematical_optimization::pdlp::sharded_backend {

namespace shx = cuda::experimental::sharded;
using cuda::experimental::places::place_group;

namespace {

// The place group is a DEVICE-level resource scope (green-context stream
// pools + per-domain memory pools), while cuOpt's resource carrier -- the
// raft handle -- is per-solve and plural (solver handles, the barrier thread,
// batch climbers, grpc workers). So the group lives in a per-device registry,
// and every handle whose solve adopts a matrix holds a keep-alive reference
// in its raft custom_resource slot: one group per device shared across
// concurrent solves, owned through the handle like the other library handles
// (cusparse/cublas precedent), and torn down when the last owner (handle or
// adopted matrix) dies -- inside main(), before CUDA runtime shutdown, which
// the previous process-static singleton could not guarantee.
struct group_ref {  // default-constructible: lives in the handle's custom slot
  std::shared_ptr<place_group> group;
};

std::shared_ptr<place_group> group_for_current_device(const raft::handle_t& handle)
{
  static std::mutex mutex;
  static std::map<int, std::weak_ptr<place_group>> registry;

  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess) { return nullptr; }

  std::shared_ptr<place_group> sp;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto& weak = registry[device];
    sp         = weak.lock();
    if (!sp) {
      try {
        sp = std::make_shared<place_group>(place_group::by_locality_domains());
      } catch (...) {
        sp = nullptr;
      }
      if (sp && sp->size() < 2) { sp = nullptr; }
      if (!sp) {
        static bool warned = false;
        if (!warned) {
          warned = true;
          std::fprintf(stderr,
                       "[cuopt sharded backend] < 2 locality domains available "
                       "on device %d; backend disabled\n",
                       device);
        }
        return nullptr;
      }
      weak = sp;
    }
  }
  // Keep-alive on the handle: the group survives at least as long as the
  // solve using it (each adopted matrix holds its own reference too).
  raft::resource::get_custom_resource<group_ref>(handle)->group = sp;
  return sp;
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
  auto group = group_for_current_device(handle);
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
