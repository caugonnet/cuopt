/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 *
 * PROTOTYPE — locality-sharded sparse-product shim, implementation.
 *
 * THE ONLY TRANSLATION UNIT that includes the CCCL cudax sharded headers:
 * compiled with its own include directories (CUOPT_SHARDED_CCCL_DIR), so the
 * RAPIDS CCCL pin used by the rest of cuOpt never meets the sharded tree.
 * Without CUOPT_HAS_SHARDED_CCCL the file compiles to pure forwarders.
 */

#include "sharded_shim.hpp"

#include <cstdio>
#include <cstdlib>

#ifdef CUOPT_HAS_SHARDED_CCCL

#include <cuda/experimental/__sharded/sparse.cuh>
#include <cuda/experimental/sharded.cuh>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace cuopt::sharded_shim {

namespace shx = cuda::experimental::sharded;
using cuda::experimental::places::make_locality_domain_grid;
using cuda::experimental::places::place_group;

namespace {

// Coverage counters: how many calls the shim served on the sharded path vs
// forwarded to stock cuSPARSE. Printed at exit when logging is on (plain
// fprintf, no CUDA — safe during static destruction).
std::atomic<uint64_t> n_spmv_served{0}, n_spmv_forwarded{0};
std::atomic<uint64_t> n_spmm_served{0}, n_spmm_forwarded{0};

bool log_enabled()
{
  static const bool v = [] {
    const char* e = std::getenv("CUOPT_SHARDED_LOG");
    const bool on = e != nullptr && e[0] == '1';
    if (on) {
      std::atexit([] {
        std::fprintf(stderr,
                     "[sharded_shim] coverage: spmv %lu served / %lu forwarded, spmm %lu served / %lu forwarded\n",
                     static_cast<unsigned long>(n_spmv_served.load()),
                     static_cast<unsigned long>(n_spmv_forwarded.load()),
                     static_cast<unsigned long>(n_spmm_served.load()),
                     static_cast<unsigned long>(n_spmm_forwarded.load()));
      });
    }
    return on;
  }();
  return v;
}

// Process-lifetime resource scope (deliberately leaked: teardown order vs
// the CUDA runtime shutdown is not worth managing in a prototype shim).
place_group& group()
{
  static place_group* g = new place_group(make_locality_domain_grid());
  return *g;
}

shx::cusparse_handles& handles()
{
  static shx::cusparse_handles* h = new shx::cusparse_handles(group());
  return *h;
}

// One adopted matrix per live cuSPARSE descriptor, keyed by the descriptor
// handle; the shape/pointers the descriptor held at adoption are remembered
// so any change (re-created descriptor, redirected structure pointers,
// swapped value arrays) triggers re-adoption. In-place VALUE mutation keeps
// the same pointers and is transparent (the shards alias the arrays).
struct entry_t {
  int64_t rows = 0, cols = 0, nnz = 0;
  void *offsets = nullptr, *colinds = nullptr, *values = nullptr;
  std::unique_ptr<shx::sharded_csr<double>> A;
  std::unique_ptr<shx::spmv_plan<double>> spmv_plan;
  std::unordered_map<int64_t, std::unique_ptr<shx::spmm_plan<double>>> spmm_plans;  // by n_cols
};

std::mutex registry_mutex;
// Deliberately leaked, like the group and handles: entries own per-place
// device memory (rebased offsets) whose deallocation cannot run during
// static destruction after CUDA teardown.
std::unordered_map<cusparseSpMatDescr_t, entry_t>& get_registry()
{
  static auto* r = new std::unordered_map<cusparseSpMatDescr_t, entry_t>();
  return *r;
}

// Adopt (or re-adopt) the matrix behind @p mat. Returns nullptr when the
// descriptor is not a plain int32/FP64 zero-based CSR the tier can serve.
entry_t* lookup(cusparseSpMatDescr_t mat)
{
  int64_t rows = 0, cols = 0, nnz = 0;
  void *offsets = nullptr, *colinds = nullptr, *values = nullptr;
  cusparseIndexType_t row_t, col_t;
  cusparseIndexBase_t base;
  cudaDataType vt;
  if (cusparseCsrGet(mat, &rows, &cols, &nnz, &offsets, &colinds, &values, &row_t, &col_t, &base, &vt) !=
      CUSPARSE_STATUS_SUCCESS) {
    return nullptr;  // not CSR
  }
  if (row_t != CUSPARSE_INDEX_32I || col_t != CUSPARSE_INDEX_32I || base != CUSPARSE_INDEX_BASE_ZERO ||
      vt != CUDA_R_64F || nnz == 0) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(registry_mutex);
  entry_t& e = get_registry()[mat];
  if (e.A && e.rows == rows && e.cols == cols && e.nnz == nnz && e.offsets == offsets && e.colinds == colinds &&
      e.values == values) {
    return &e;
  }
  // (Re-)adopt: zero-copy aliasing of the pointers the descriptor holds.
  e = entry_t{};
  e.rows    = rows;
  e.cols    = cols;
  e.nnz     = nnz;
  e.offsets = offsets;
  e.colinds = colinds;
  e.values  = values;
  e.A       = std::make_unique<shx::sharded_csr<double>>(shx::sharded_csr<double>::adopt(
    group(), rows, cols, static_cast<const int*>(offsets), static_cast<int*>(colinds), static_cast<double*>(values)));
  e.spmv_plan = std::make_unique<shx::spmv_plan<double>>(handles(), *e.A);
  if (log_enabled()) {
    std::fprintf(stderr,
                 "[sharded_shim] adopted CSR %p: %ld x %ld, nnz %ld, %zu shards\n",
                 static_cast<void*>(mat),
                 static_cast<long>(rows),
                 static_cast<long>(cols),
                 static_cast<long>(nnz),
                 e.A->num_shards());
  }
  return &e;
}

cusparseStatus_t forward_spmv(cusparseHandle_t handle,
                              cusparseOperation_t op_a,
                              const double* alpha,
                              cusparseSpMatDescr_t mat_a,
                              cusparseDnVecDescr_t vec_x,
                              const double* beta,
                              cusparseDnVecDescr_t vec_y,
                              cusparseSpMVAlg_t alg,
                              double* buffer,
                              cudaStream_t stream)
{
  ++n_spmv_forwarded;
  cusparseStatus_t st = cusparseSetStream(handle, stream);
  if (st != CUSPARSE_STATUS_SUCCESS) { return st; }
  return cusparseSpMV(handle, op_a, alpha, mat_a, vec_x, beta, vec_y, CUDA_R_64F, alg, buffer);
}

cusparseStatus_t forward_spmm(cusparseHandle_t handle,
                              cusparseOperation_t op_a,
                              cusparseOperation_t op_b,
                              const double* alpha,
                              cusparseSpMatDescr_t mat_a,
                              cusparseDnMatDescr_t mat_b,
                              const double* beta,
                              cusparseDnMatDescr_t mat_c,
                              cusparseSpMMAlg_t alg,
                              double* buffer,
                              cudaStream_t stream)
{
  ++n_spmm_forwarded;
  cusparseStatus_t st = cusparseSetStream(handle, stream);
  if (st != CUSPARSE_STATUS_SUCCESS) { return st; }
  return cusparseSpMM(handle, op_a, op_b, alpha, mat_a, mat_b, beta, mat_c, CUDA_R_64F, alg, buffer);
}

}  // namespace

bool enabled()
{
  static const bool v = [] {
    const char* e = std::getenv("CUOPT_SHARDED_SPMV");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

cusparseStatus_t spmv_f64(cusparseHandle_t handle,
                          cusparseOperation_t op_a,
                          const double* d_alpha,
                          cusparseSpMatDescr_t mat_a,
                          cusparseDnVecDescr_t vec_x,
                          const double* d_beta,
                          cusparseDnVecDescr_t vec_y,
                          cusparseSpMVAlg_t alg,
                          double* external_buffer,
                          cudaStream_t stream)
{
  if (!enabled() || op_a != CUSPARSE_OPERATION_NON_TRANSPOSE || alg != CUSPARSE_SPMV_CSR_ALG2) {
    return forward_spmv(handle, op_a, d_alpha, mat_a, vec_x, d_beta, vec_y, alg, external_buffer, stream);
  }
  entry_t* e = lookup(mat_a);
  if (e == nullptr) {
    return forward_spmv(handle, op_a, d_alpha, mat_a, vec_x, d_beta, vec_y, alg, external_buffer, stream);
  }
  int64_t xn = 0, yn = 0;
  void *x = nullptr, *y = nullptr;
  cudaDataType xt, yt;
  if (cusparseDnVecGet(vec_x, &xn, &x, &xt) != CUSPARSE_STATUS_SUCCESS ||
      cusparseDnVecGet(vec_y, &yn, &y, &yt) != CUSPARSE_STATUS_SUCCESS || xt != CUDA_R_64F || yt != CUDA_R_64F ||
      xn != e->cols || yn != e->rows) {
    return forward_spmv(handle, op_a, d_alpha, mat_a, vec_x, d_beta, vec_y, alg, external_buffer, stream);
  }
  try {
    e->A->fork_from(stream);
    shx::spmv(*e->spmv_plan, static_cast<const double*>(x), static_cast<double*>(y), d_alpha, d_beta);
    e->A->join_into(stream);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[sharded_shim] spmv fell back after error: %s\n", ex.what());
    return forward_spmv(handle, op_a, d_alpha, mat_a, vec_x, d_beta, vec_y, alg, external_buffer, stream);
  }
  ++n_spmv_served;
  return CUSPARSE_STATUS_SUCCESS;
}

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
                          cudaStream_t stream)
{
  if (!enabled() || op_a != CUSPARSE_OPERATION_NON_TRANSPOSE || op_b != CUSPARSE_OPERATION_NON_TRANSPOSE ||
      alg != CUSPARSE_SPMM_CSR_ALG3) {
    return forward_spmm(handle, op_a, op_b, d_alpha, mat_a, mat_b, d_beta, mat_c, alg, external_buffer, stream);
  }
  entry_t* e = lookup(mat_a);
  if (e == nullptr) {
    return forward_spmm(handle, op_a, op_b, d_alpha, mat_a, mat_b, d_beta, mat_c, alg, external_buffer, stream);
  }
  int64_t brows = 0, bcols = 0, bld = 0, crows = 0, ccols = 0, cld = 0;
  void *b = nullptr, *c = nullptr;
  cudaDataType bt, ct;
  cusparseOrder_t border, corder;
  if (cusparseDnMatGet(mat_b, &brows, &bcols, &bld, &b, &bt, &border) != CUSPARSE_STATUS_SUCCESS ||
      cusparseDnMatGet(mat_c, &crows, &ccols, &cld, &c, &ct, &corder) != CUSPARSE_STATUS_SUCCESS ||
      bt != CUDA_R_64F || ct != CUDA_R_64F || border != CUSPARSE_ORDER_ROW || corder != CUSPARSE_ORDER_ROW ||
      brows != e->cols || crows != e->rows || bcols != ccols || bld != bcols || cld != ccols) {
    return forward_spmm(handle, op_a, op_b, d_alpha, mat_a, mat_b, d_beta, mat_c, alg, external_buffer, stream);
  }
  try {
    auto& plan = e->spmm_plans[bcols];
    if (!plan) { plan = std::make_unique<shx::spmm_plan<double>>(handles(), *e->A, bcols); }
    e->A->fork_from(stream);
    shx::spmm(*plan, static_cast<const double*>(b), static_cast<double*>(c), d_alpha, d_beta);
    e->A->join_into(stream);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[sharded_shim] spmm fell back after error: %s\n", ex.what());
    return forward_spmm(handle, op_a, op_b, d_alpha, mat_a, mat_b, d_beta, mat_c, alg, external_buffer, stream);
  }
  ++n_spmm_served;
  return CUSPARSE_STATUS_SUCCESS;
}

}  // namespace cuopt::sharded_shim

#else  // !CUOPT_HAS_SHARDED_CCCL: pure forwarders, no CCCL anywhere.

namespace cuopt::sharded_shim {

bool enabled() { return false; }

cusparseStatus_t spmv_f64(cusparseHandle_t handle,
                          cusparseOperation_t op_a,
                          const double* d_alpha,
                          cusparseSpMatDescr_t mat_a,
                          cusparseDnVecDescr_t vec_x,
                          const double* d_beta,
                          cusparseDnVecDescr_t vec_y,
                          cusparseSpMVAlg_t alg,
                          double* external_buffer,
                          cudaStream_t stream)
{
  cusparseStatus_t st = cusparseSetStream(handle, stream);
  if (st != CUSPARSE_STATUS_SUCCESS) { return st; }
  return cusparseSpMV(handle, op_a, d_alpha, mat_a, vec_x, d_beta, vec_y, CUDA_R_64F, alg, external_buffer);
}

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
                          cudaStream_t stream)
{
  cusparseStatus_t st = cusparseSetStream(handle, stream);
  if (st != CUSPARSE_STATUS_SUCCESS) { return st; }
  return cusparseSpMM(handle, op_a, op_b, d_alpha, mat_a, mat_b, d_beta, mat_c, CUDA_R_64F, alg, external_buffer);
}

}  // namespace cuopt::sharded_shim

#endif  // CUOPT_HAS_SHARDED_CCCL
