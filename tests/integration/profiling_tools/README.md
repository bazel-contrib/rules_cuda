# GPU profiling integration fixture

This standalone workspace requires a real GPU, a CUDA 13.2-compatible driver, and
Nsight profiling permissions. It explicitly enables optional tool archives; it is
not part of the CPU-only utility CI suite.

`probe` launches `rules_cuda_profile_kernel` twice with distinct inputs and allocation
lifetimes. It checks every output element, both boundary guards, and CUDA allocation,
copy, launch, synchronization and free results. It reports the actual GPU, SM, and
runtime/compiled CPU architectures. `--fail` returns 23 after successful GPU work,
so profiler exit propagation can be checked independently of CUDA errors.

From this directory, choose the architecture of your GPU (`sm_89` is Ada):

```sh
bazel test --@rules_cuda//cuda:archs=sm_89 --test_output=all :probe_x86_64_test
bazel test --@rules_cuda//cuda:archs=sm_89 --test_output=all \
  --run_under='@rules_cuda//tools/nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=true -o /%q{TEST_UNDECLARED_OUTPUTS_DIR}/report' \
  :probe_x86_64_test
bazel test --@rules_cuda//cuda:archs=sm_89 --test_output=all \
  --run_under='@rules_cuda//tools/ncu --set basic --kernel-name rules_cuda_profile_kernel --launch-count 1' \
  :probe_x86_64_test
```

The Systems summary must contain **two** kernel instances, not just a successful
application exit. Compute must print kernel metrics; `ERR_NVGPUCTRPERM` is a profiling
failure even when the application's numerical checks pass. Do not silently skip it.
For interactive local elevation, use
`bazel run --run_under='@rules_cuda//tools/ncu:sudo --set basic --launch-count 1' :probe`.
See the [tooling guide](../../../docs/mkdocs/user/cuda_tools.md#profile-kernels)
for noninteractive test authorization and sudo environment filtering.
Systems reports appear in the test's `test.outputs` archive/directory. For failure
propagation, repeat a passing profiler test with `--test_arg=--fail`: Bazel must fail
and `test.xml` must report the failure. Run Compute and Systems separately.

For binary inspection, build `:probe`, save its absolute path before `bazel run`, and
run `@rules_cuda//tools/cuobjdump -- --dump-sass <absolute-binary>`. Extract its cubin
with `cuobjdump --extract-elf all` from a writable temporary directory, then run
`@rules_cuda//tools/nvdisasm -- <absolute-cubin>`. Both disassemblies must name
`rules_cuda_profile_kernel`. Remove the extraction directory when finished.

## ARM device execution from an x86 client

Supply your own remote executor, ARM cross compiler and worker execution properties;
this public workspace contains no organization-specific endpoints or worker labels.
Register an x86 compiler execution platform **before** the ARM GPU execution platform.
The ARM GPU platform may inherit `:linux_arm64_test` and add your scheduler's device
properties. Then run `:probe_aarch64_test` with:

- `--platforms=<ARM target platform>`
- `--extra_execution_platforms=<x86 compiler platform>,<ARM GPU platform>`
- `--extra_toolchains=<x86-to-ARM C++ toolchain>`
- `--host_platform=<x86 compiler platform>`
- `--@rules_cuda//cuda:exec_platform=linux-x86_64`
- `--@rules_cuda//cuda:aarch64=sbsa`
- `--@rules_cuda//cuda:archs=sm_110` for Thor

The test rule forwards the compiled binary without an intervening shell or compiler
toolchain on the device. CPU constraints apply only to test execution. Use `aquery`
to verify compiler actions select x86 and the TestRunner selects ARM; with `--run_under`,
verify the profiler runfiles also come from the ARM redistributable. Check the runtime
architecture and GPU name in the test log. An unavailable worker or successful
cross-build alone does not validate execution or profiling on that device.
