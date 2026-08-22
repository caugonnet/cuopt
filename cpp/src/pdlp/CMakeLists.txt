# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

# Core LP files always included
set(LP_CORE_FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/solver_settings.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/optimization_problem.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/cpu_optimization_problem.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/backend_selection.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/utilities/problem_checking.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/solve.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/pdlp.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/pdhg.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/solver_solution.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/solution_conversion.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/saddle_point.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/cusparse_view.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/pdlp_warm_start_data.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/cpu_pdlp_warm_start_data.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/initial_scaling_strategy/initial_scaling.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/step_size_strategy/adaptive_step_size_strategy.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/restart_strategy/pdlp_restart_strategy.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/restart_strategy/weighted_average_solution.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/restart_strategy/localized_duality_gap_container.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/termination_strategy/termination_strategy.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/termination_strategy/infeasibility_information.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/termination_strategy/convergence_information.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/optimal_batch_size_handler/optimal_batch_size_handler.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/utilities/ping_pong_graph.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/distributed_pdlp/shard.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/distributed_pdlp/multi_gpu_engine.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/distributed_pdlp/distributed_algorithms.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/distributed_pdlp/distributed_utils.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/distributed_pdlp/partitioner.cpp
)

# Locality-domain sharded SpMV backend (feasibility study): the real
# implementation compiles against the CCCL checkout carrying
# <cuda/experimental/sharded.cuh> -- ONLY that one TU sees those headers
# (plain -I precedes the pinned CCCL's -isystem) -- otherwise a permanently
# disabled stub keeps the build identical.
set(CUOPT_SHARDED_BACKEND_CCCL_DIR "" CACHE PATH
    "CCCL checkout providing <cuda/experimental/sharded.cuh>; enables the locality-domain sharded SpMV backend")
if(CUOPT_SHARDED_BACKEND_CCCL_DIR)
  list(APPEND LP_CORE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/sharded_spmv_backend.cu)
  set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/sharded_spmv_backend.cu
    DIRECTORY ${CMAKE_SOURCE_DIR}
    PROPERTIES INCLUDE_DIRECTORIES
    "${CUOPT_SHARDED_BACKEND_CCCL_DIR}/cudax/include;${CUOPT_SHARDED_BACKEND_CCCL_DIR}/libcudacxx/include;${CUOPT_SHARDED_BACKEND_CCCL_DIR}/cub;${CUOPT_SHARDED_BACKEND_CCCL_DIR}/thrust")
else()
  list(APPEND LP_CORE_FILES ${CMAKE_CURRENT_SOURCE_DIR}/sharded_spmv_backend_stub.cpp)
endif()

# C and Python adapter files
set(LP_ADAPTER_FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/utilities/cython_solve.cu
  ${CMAKE_CURRENT_SOURCE_DIR}/cuopt_c.cpp
)

# Choose which files to include based on build mode
if(SKIP_C_PYTHON_ADAPTERS)
  set(LP_SRC_FILES ${LP_CORE_FILES})
else()
  set(LP_SRC_FILES ${LP_CORE_FILES} ${LP_ADAPTER_FILES})
endif()

set(CUOPT_SRC_FILES ${CUOPT_SRC_FILES} ${LP_SRC_FILES} PARENT_SCOPE)
