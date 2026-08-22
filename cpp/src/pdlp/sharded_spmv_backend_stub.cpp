/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

// Stub for builds without CUOPT_SHARDED_BACKEND_CCCL_DIR: the backend is
// permanently disabled and none of its entry points are reachable.

#include "sharded_spmv_backend.hpp"

namespace cuopt::mathematical_optimization::pdlp::sharded_backend {

bool enabled() { return false; }
bool spmv_arm_enabled() { return false; }
bool spmm_arm_enabled() { return false; }

struct matrix {};
void matrix_deleter::operator()(matrix* m) const noexcept { delete m; }

matrix_ptr adopt_csr(const raft::handle_t&, std::int64_t, std::int64_t, const int*, const int*, const double*)
{
  return nullptr;
}

void spmv(matrix&, const double*, double*, double, double, cudaStream_t) {}

void spmm(matrix&, const double*, double*, std::int64_t, double, double, cudaStream_t) {}

}  // namespace cuopt::mathematical_optimization::pdlp::sharded_backend
