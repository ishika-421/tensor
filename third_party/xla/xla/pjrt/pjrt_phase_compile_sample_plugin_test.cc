/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/pjrt/pjrt_phase_compile_sample_plugin.h"

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/reference/Api.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_cpu_internal.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_phase_compile_extension.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_phase_compile.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology_description.h"
#include "xla/pjrt/proto/pjrt_partial_program.pb.h"

namespace pjrt {
namespace {

constexpr absl::string_view kStablehloModuleStr = R"(
  module {
    func.func @main(%arg0: tensor<4xi32>) -> tensor<4xi32> {
      %0 = stablehlo.constant dense<0> : tensor<4xi32>
      %1 = stablehlo.add %arg0, %0 : tensor<4xi32>
      func.return %1 : tensor<4xi32>
    }
  }
  )";

constexpr absl::string_view kPhaseName = "stablehlo_to_optimized_stablehlo";

std::vector<xla::PjRtPartialProgramProto> PrepareInputPartialPrograms(
    const std::string& next_phase, size_t program_format) {
  std::string program_code{kStablehloModuleStr};

  mlir::MLIRContext context;
  mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> stablehlo_module =
      mlir::stablehlo::parseStablehloModule(program_code, context);
  if (mlir::failed(stablehlo_module)) {
    exit(1);
  }

  auto bytecode_status =
      pjrt::phase_compile_sample_plugin::StableHLOTypeSerialization::Serialize(
          *stablehlo_module);
  if (!bytecode_status.ok()) {
    exit(1);
  }

  xla::PjRtPartialProgramProto partial_program;
  partial_program.set_program(*bytecode_status);
  partial_program.set_program_format(program_format);
  partial_program.set_generating_phase("n/a");
  partial_program.add_next_phases({next_phase});
  partial_program.set_version("1.0");

  return {partial_program};
}

absl::StatusOr<std::vector<xla::PjRtPartialProgramProto>>
PrepareInputPartialProgramsAndRunPhase(
    const std::string& next_phase, size_t program_format,
    const std::vector<std::string>& phases_to_run, const PJRT_Api* api) {
  // Prepare the input programs.
  auto partial_programs_in =
      PrepareInputPartialPrograms(next_phase, program_format);

  // Get the phase compile extension wrapper.
  absl::StatusOr<std::unique_ptr<pjrt::PhaseCompileExtensionWrapper>>
      phase_compile_extension_wrapper =
          pjrt::PhaseCompileExtensionWrapper::Create(api);
  EXPECT_OK(phase_compile_extension_wrapper.status());

  // Run the partial compile phase.
  auto topology_description = xla::CpuTopologyDescription(
      xla::CpuId(), xla::CpuName(), "<unknown>",
      std::vector<xla::CpuTopology::CpuDevice>(), std::vector<std::string>());
  auto partial_programs_out =
      (*phase_compile_extension_wrapper)
          ->RunPhases(xla::CompileOptions(), partial_programs_in,
                      topology_description, phases_to_run);

  return partial_programs_out;
}

class PhaseCompileTest : public ::testing::Test {
 protected:
  static const PJRT_Api* api_;
  static void SetUpTestSuite() {
    api_ = cpu_plugin::GetCpuPjrtApi();
    auto phase_compile_extension =
        pjrt::FindExtension<PJRT_PhaseCompile_Extension>(
            api_, PJRT_Extension_Type::PJRT_Extension_Type_PhaseCompile);

    // Replace the default phase compile extension with a sample plugin
    // extension.
    PJRT_PhaseCompile_Extension sample_plugin_phase_compile_extension =
        pjrt::phase_compile_sample_plugin::CreateSamplePhaseCompileExtension();
    phase_compile_extension->phase_compile_get_compiler =
        sample_plugin_phase_compile_extension.phase_compile_get_compiler;
    phase_compile_extension->phase_compile_destroy_compiler =
        sample_plugin_phase_compile_extension.phase_compile_destroy_compiler;
  }
  static void TearDownTestSuite() {}
};

const PJRT_Api* PhaseCompileTest::api_ = nullptr;

// Test that the phase compile extension has none of the callbacks set
// to null.
TEST_F(PhaseCompileTest, TestExtensionRegistration) {
  // Create a phase compile extension.
  PJRT_PhaseCompile_Extension phase_compile_extension =
      pjrt::phase_compile_sample_plugin::CreateSamplePhaseCompileExtension();

  EXPECT_NE(phase_compile_extension.phase_compile_get_compiler, nullptr);
  EXPECT_NE(phase_compile_extension.phase_compile_destroy_compiler, nullptr);
  EXPECT_NE(phase_compile_extension.phase_compile_run_phases, nullptr);
  EXPECT_NE(phase_compile_extension.phase_compile_get_phase_names, nullptr);
  EXPECT_NE(phase_compile_extension.phase_compile_c_buffers_destroy, nullptr);
}

/***********************************
// Testing the RunPhases API.
***********************************/

// Test the correct usage of the RunPhases API.
TEST_F(PhaseCompileTest, RunPhases) {
  // Prepare the input programs and run the phase.
  auto partial_programs_out = PrepareInputPartialProgramsAndRunPhase(
      std::string(kPhaseName),
      /*program_format=*/0,  // 0 expresses StableHLO bytecode per the
                             // sample plugin used in this test.
      std::vector<std::string>{std::string(kPhaseName)}, api_);

  EXPECT_OK(partial_programs_out.status());

  // Print the output programs.
  for (auto& partial_program : *partial_programs_out) {
    mlir::MLIRContext context;
    auto deserialized_module =
        phase_compile_sample_plugin::StableHLOTypeSerialization::Deserialize(
            partial_program.program(), context);
    EXPECT_OK(deserialized_module.status());
  }
}

TEST_F(PhaseCompileTest, TestPhaseCompileExtensionForGetAndDestroyCompiler) {
  // Create a phase compile extension.
  PJRT_PhaseCompile_Extension phase_compile_extension =
      pjrt::phase_compile_sample_plugin::CreateSamplePhaseCompileExtension();

  // Get the phase compiler.
  PJRT_PhaseCompile_Get_Compiler_Args get_compiler_args;
  get_compiler_args.struct_size = sizeof(PJRT_PhaseCompile_Get_Compiler_Args);
  get_compiler_args.extension_start = &phase_compile_extension.base;
  PJRT_Error* error =
      phase_compile_extension.phase_compile_get_compiler(&get_compiler_args);
  ASSERT_EQ(error, nullptr);

  // Destroy the phase compiler.
  PJRT_PhaseCompile_Destroy_Compiler_Args destroy_compiler_args;
  destroy_compiler_args.struct_size =
      sizeof(PJRT_PhaseCompile_Destroy_Compiler_Args);
  destroy_compiler_args.extension_start = &phase_compile_extension.base;
  destroy_compiler_args.phase_compiler = get_compiler_args.phase_compiler;
  phase_compile_extension.phase_compile_destroy_compiler(
      &destroy_compiler_args);
}

// Test the RunPhases API with empty input programs.
TEST_F(PhaseCompileTest, ConsumeEmptyPrograms) {
  absl::StatusOr<std::unique_ptr<pjrt::PhaseCompileExtensionWrapper>>
      phase_compile_extension_wrapper =
          pjrt::PhaseCompileExtensionWrapper::Create(api_);
  EXPECT_OK(phase_compile_extension_wrapper.status());

  // Prepare the input programs.
  std::vector<xla::PjRtPartialProgramProto> partial_programs_in = {};

  // Run the partial compile phase.
  std::vector<std::string> phases_to_run = {std::string(kPhaseName)};
  auto topology_description = xla::CpuTopologyDescription(
      xla::CpuId(), xla::CpuName(), "<unknown>",
      std::vector<xla::CpuTopology::CpuDevice>(), std::vector<std::string>());
  auto partial_programs_out =
      (*phase_compile_extension_wrapper)
          ->RunPhases(xla::CompileOptions(), partial_programs_in,
                      topology_description, phases_to_run);
  EXPECT_FALSE(partial_programs_out.ok());
  EXPECT_EQ(partial_programs_out.status().message(),
            "Input partial programs cannot be empty");
}

// Test the RunPhases API with an empty phases to run.
TEST_F(PhaseCompileTest, ConsumeEmptyPhases) {
  // Prepare the input programs and run the phase.
  auto partial_programs_out = PrepareInputPartialProgramsAndRunPhase(
      std::string(kPhaseName),
      /*program_format=*/0, std::vector<std::string>{}, api_);
  EXPECT_FALSE(partial_programs_out.ok());
  EXPECT_EQ(partial_programs_out.status().message(),
            "Phases to run cannot be empty");
}

// Test the RunPhases API with an empty phase name.
TEST_F(PhaseCompileTest, ConsumeEmptyPhaseName) {
  // Prepare the input programs and run the phase.
  auto partial_programs_out = PrepareInputPartialProgramsAndRunPhase(
      std::string(kPhaseName),
      /*program_format=*/0, std::vector<std::string>{""}, api_);
  EXPECT_FALSE(partial_programs_out.ok());
  EXPECT_EQ(partial_programs_out.status().message(),
            "Phase name cannot be empty");
}

// Plugin-agnostic validation: Test the RunPhases API with an incompatible
// phase: one that is not expected to be run on the input programs.
TEST_F(PhaseCompileTest, PluginAgnosticValidation) {
  // Prepare the input programs and run the phase.
  auto partial_programs_out = PrepareInputPartialProgramsAndRunPhase(
      std::string(kPhaseName),
      /*program_format=*/0, std::vector<std::string>{"IllegalPhaseName"}, api_);
  EXPECT_FALSE(partial_programs_out.ok());
  EXPECT_EQ(partial_programs_out.status().message(),
            "Input partial program cannot be consumed by a phase with name "
            "IllegalPhaseName");
}

// Plugin-specific validation: Test the RunPhases API with unexpected input
// format.
TEST_F(PhaseCompileTest, PluginSpecificValidation) {
  // Prepare the input programs and run the phase.
  auto partial_programs_out = PrepareInputPartialProgramsAndRunPhase(
      std::string(kPhaseName),
      /*program_format=*/1,  // 1 expresses some format which is not
                             // expected by the sample plugin used in this
                             // test for the kPhaseName phase.
      std::vector<std::string>{std::string(kPhaseName)}, api_);
  EXPECT_FALSE(partial_programs_out.ok());
  EXPECT_EQ(partial_programs_out.status().message(),
            "Input programs are not in expected format.");
}

// Test the RunPhases API with unregistered phases.
TEST_F(PhaseCompileTest, UnregisteredPhase) {
  // Prepare the input programs and run the phase.
  auto partial_programs_out = PrepareInputPartialProgramsAndRunPhase(
      std::string("SomeOtherPhase"),
      /*program_format=*/1,  // 1 expresses some format which is not
                             // expected by the sample plugin used in this
                             // test for the kPhaseName phase.
      std::vector<std::string>{"SomeOtherPhase"}, api_);
  EXPECT_FALSE(partial_programs_out.ok());
  EXPECT_EQ(
      partial_programs_out.status().message(),
      "No phase compiler/validator registered with phase name SomeOtherPhase");
}

/***********************************
// Testing the GetPhaseNames API.
***********************************/

// Test the correct usage of the GetPhaseNames API.
TEST_F(PhaseCompileTest, GetPhaseNames) {
  absl::StatusOr<std::unique_ptr<pjrt::PhaseCompileExtensionWrapper>>
      phase_compile_extension_wrapper =
          pjrt::PhaseCompileExtensionWrapper::Create(api_);
  EXPECT_OK(phase_compile_extension_wrapper.status());

  auto phase_names_status = (*phase_compile_extension_wrapper)->GetPhaseNames();
  EXPECT_OK(phase_names_status.status());
  std::vector<std::string> phase_names = *phase_names_status;
  EXPECT_EQ(phase_names.size(), 1);
  EXPECT_EQ(phase_names[0], kPhaseName);
}

}  // namespace
}  // namespace pjrt
