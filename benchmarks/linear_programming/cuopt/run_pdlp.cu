/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */

#include <cuopt/mathematical_optimization/io/parser.hpp>
#include <cuopt/mathematical_optimization/optimization_problem_interface.hpp>
#include <cuopt/mathematical_optimization/pdlp/solver_solution.hpp>
#include <cuopt/mathematical_optimization/solve.hpp>
#include <cuopt/mathematical_optimization/solver_settings.hpp>

#include <raft/sparse/detail/cusparse_wrappers.h>
#include <raft/core/cusparse_macros.hpp>
#include <raft/core/handle.hpp>

#include <argparse/argparse.hpp>

#include <cmath>
#include <iomanip>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <rmm/mr/pool_memory_resource.hpp>

#include "benchmark_helper.hpp"

static void parse_arguments(argparse::ArgumentParser& program)
{
  program.add_argument("--path").help("path to mps file").required();

  program.add_argument("--time-limit")
    .help("Time limit in seconds")
    .default_value(3600.0)
    .scan<'g', double>();

  program.add_argument("--iteration-limit")
    .help("Iteration limit")
    .default_value(std::numeric_limits<int>::max())
    .scan<'i', int>();

  program.add_argument("--optimality-tolerance")
    .help("Optimality tolerance")
    .default_value(1e-4)
    .scan<'g', double>();

  // TODO replace all comments with Stable2 with Stable3
  program.add_argument("--pdlp-solver-mode")
    .help("Solver mode for PDLP. Possible values: Stable3 (default), Methodical1, Fast1")
    .default_value("Stable3")
    .choices("Stable3", "Stable2", "Stable1", "Methodical1", "Fast1");

  program.add_argument("--method")
    .help(
      "Method to solve the linear programming problem. 0: Concurrent (default), 1: PDLP, 2: "
      "DualSimplex, 3: Barrier")
    .default_value(0)
    .scan<'i', int>()
    .choices(0, 1, 2, 3);

  program.add_argument("--crossover")
    .help("Enable crossover. 0: disabled (default), 1: enabled")
    .default_value(0)
    .scan<'i', int>()
    .choices(0, 1);

  program.add_argument("--pdlp-hyper-params-path")
    .help(
      "Path to PDLP hyper-params file to configure PDLP solver. Has priority over PDLP solver "
      "modes.");

  program.add_argument("--presolver")
    .help("Presolver to use. Possible values: None, Papilo, PSLP, Default")
    .default_value("Default")
    .choices("None", "Papilo", "PSLP", "Default");

  program.add_argument("--solution-path").help("Path where solution file will be generated");

  program.add_argument("--batch")
    .help("Batch PDLP: solve the instance as a fixed batch of N identical climbers (0 = off)")
    .default_value(0)
    .scan<'i', int>();

  program.add_argument("--pdlp-precision")
    .help(
      "PDLP precision mode. default: native type, single: FP32 internally, "
      "double: FP64 explicitly, mixed: mixed-precision SpMV (FP32 matrix, FP64 vectors).")
    .default_value(std::string("default"))
    .choices("default", "single", "double", "mixed");
}

static cuopt::mathematical_optimization::presolver_t string_to_presolver(
  const std::string& presolver)
{
  if (presolver == "None") return cuopt::mathematical_optimization::presolver_t::None;
  if (presolver == "Papilo") return cuopt::mathematical_optimization::presolver_t::Papilo;
  if (presolver == "PSLP") return cuopt::mathematical_optimization::presolver_t::PSLP;
  if (presolver == "Default") return cuopt::mathematical_optimization::presolver_t::Default;
  return cuopt::mathematical_optimization::presolver_t::Default;
}

static cuopt::mathematical_optimization::pdlp_precision_t string_to_pdlp_precision(
  const std::string& precision)
{
  if (precision == "single")
    return cuopt::mathematical_optimization::pdlp_precision_t::SinglePrecision;
  if (precision == "double")
    return cuopt::mathematical_optimization::pdlp_precision_t::DoublePrecision;
  if (precision == "mixed")
    return cuopt::mathematical_optimization::pdlp_precision_t::MixedPrecision;
  return cuopt::mathematical_optimization::pdlp_precision_t::DefaultPrecision;
}

static cuopt::mathematical_optimization::pdlp_solver_mode_t string_to_pdlp_solver_mode(
  const std::string& mode)
{
  if (mode == "Stable1") return cuopt::mathematical_optimization::pdlp_solver_mode_t::Stable1;
  if (mode == "Stable2")
    return cuopt::mathematical_optimization::pdlp_solver_mode_t::Stable2;
  else if (mode == "Methodical1")
    return cuopt::mathematical_optimization::pdlp_solver_mode_t::Methodical1;
  else if (mode == "Fast1")
    return cuopt::mathematical_optimization::pdlp_solver_mode_t::Fast1;
  else if (mode == "Stable3")
    return cuopt::mathematical_optimization::pdlp_solver_mode_t::Stable3;
  return cuopt::mathematical_optimization::pdlp_solver_mode_t::Stable3;
}

static cuopt::mathematical_optimization::pdlp_solver_settings_t<int, double> create_solver_settings(
  const argparse::ArgumentParser& program)
{
  cuopt::mathematical_optimization::pdlp_solver_settings_t<int, double> settings{};

  settings.time_limit      = program.get<double>("--time-limit");
  settings.iteration_limit = program.get<int>("--iteration-limit");
  settings.set_optimality_tolerance(program.get<double>("--optimality-tolerance"));
  settings.pdlp_solver_mode =
    string_to_pdlp_solver_mode(program.get<std::string>("--pdlp-solver-mode"));
  settings.method =
    static_cast<cuopt::mathematical_optimization::method_t>(program.get<int>("--method"));
  settings.crossover      = program.get<int>("--crossover");
  settings.presolver      = string_to_presolver(program.get<std::string>("--presolver"));
  settings.pdlp_precision = string_to_pdlp_precision(program.get<std::string>("--pdlp-precision"));

  return settings;
}

static int run_solver(const argparse::ArgumentParser& program, const raft::handle_t& handle_)
{
  auto settings = create_solver_settings(program);

  bool use_pdlp_solver_mode = true;
  if (program.is_used("--pdlp-hyper-params-path")) {
    std::string pdlp_hyper_params_path = program.get<std::string>("--pdlp-hyper-params-path");
    fill_pdlp_hyper_params(pdlp_hyper_params_path, settings.hyper_params);
    use_pdlp_solver_mode = false;
  }

  // Parse MPS file
  cuopt::mathematical_optimization::io::mps_data_model_t<int, double> op_problem =
    cuopt::mathematical_optimization::io::read_mps<int, double>(program.get<std::string>("--path"));

  // Solve LP problem
  bool problem_checking = true;
  const int batch_size  = program.get<int>("--batch");
  cuopt::mathematical_optimization::optimization_problem_solution_t<int, double> solution = [&] {
    if (batch_size > 1) {
      // Fixed-batch PDLP: N identical climbers over one matrix (SpMM path).
      settings.fixed_batch_size                    = batch_size;
      settings.generate_batch_primal_dual_solution = true;
      auto gpu_op =
        cuopt::mathematical_optimization::mps_data_model_to_optimization_problem<int, double>(
          &handle_, op_problem);
      return cuopt::mathematical_optimization::solve_lp(
        gpu_op, settings, false, use_pdlp_solver_mode, true);
    }
    return cuopt::mathematical_optimization::solve_lp(
      &handle_, op_problem, settings, problem_checking, use_pdlp_solver_mode);
  }();

  // Batch solutions are per-climber; the summary line above prints none of them.
  if (batch_size > 1) {
    for (int i = 0; i < batch_size; ++i) {
      std::cout << "Climber " << i << " objective: " << std::setprecision(10)
                << solution.get_objective_value(i) << std::endl;
    }
    for (int i = 0; i < batch_size; ++i) {
      const auto& info = solution.get_additional_termination_information(i);
      std::cout << "Climber " << i << " residuals: primal=" << std::setprecision(17)
                << info.l2_primal_residual << " dual=" << info.l2_dual_residual
                << " gap=" << info.gap << " steps=" << info.number_of_steps_taken << std::endl;
    }
    // Route-comparison checksum: the batched primal solution, climber-major.
    const auto& primal = solution.get_primal_solution();
    std::vector<double> h(primal.size());
    RAFT_CUDA_TRY(cudaMemcpy(
      h.data(), primal.data(), primal.size() * sizeof(double), cudaMemcpyDeviceToHost));
    const size_t per_climber = h.size() / batch_size;
    for (int i = 0; i < batch_size; ++i) {
      long double s = 0.0L, a = 0.0L;
      for (size_t j = i * per_climber; j < (i + 1) * per_climber; ++j) {
        s += h[j];
        a += std::abs(h[j]);
      }
      std::cout << "Climber " << i << " primal checksum: sum=" << std::setprecision(17)
                << static_cast<double>(s) << " l1=" << static_cast<double>(a) << std::endl;
    }
  }

  // Write solution to file if requested
  if (program.is_used("--solution-path"))
    solution.write_to_file(program.get<std::string>("--solution-path"), handle_.get_stream());

  return 0;
}

int main(int argc, char* argv[])
{
  // Parse binary arguments
  argparse::ArgumentParser program("solve_LP");
  parse_arguments(program);

  try {
    program.parse_args(argc, argv);
  } catch (const std::runtime_error& err) {
    std::cerr << err.what() << std::endl;
    std::cerr << program;
    return 1;
  }

  // Setup up RMM memory pool
  auto memory_resource = make_pool();
  rmm::mr::set_current_device_resource(memory_resource);

  // Initialize raft handle and running stream
  const raft::handle_t handle_{};

  return run_solver(program, handle_);
}
