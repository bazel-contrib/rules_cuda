# Profiling and binary tools

Run tests under [Nsight Systems](https://docs.nvidia.com/nsight-systems/) and
[Nsight Compute](https://docs.nvidia.com/nsight-compute/) with Bazel's `--run_under`
option, and inspect compiled device code with `cuobjdump` and `nvdisasm`. The launchers
currently support Linux. They use the tool from the configured CUDA toolkit, together
with the files the tool needs beside its executable. They do not search `PATH` for another
installation.

| Target                         | Tool           | Use                                     |
| ------------------------------ | -------------- | --------------------------------------- |
| `@rules_cuda//tools/nsys`      | Nsight Systems | Trace which kernels and API calls run   |
| `@rules_cuda//tools/ncu`       | Nsight Compute | Collect per-kernel performance counters |
| `@rules_cuda//tools/cuobjdump` | `cuobjdump`    | List and dump embedded device code      |
| `@rules_cuda//tools/nvdisasm`  | `nvdisasm`     | Disassemble a cubin                     |

Each launcher passes its arguments through to the tool. `ncu` additionally defaults to
`--target-processes all` so that it also profiles child processes.

## Trace the kernels a test launches

```sh
bazel test \
    --run_under='@rules_cuda//tools/nsys profile --trace=cuda --stats=true --force-overwrite=true -o /tmp/report' \
    //path/to:gpu_test
```

`--stats=true` prints summaries such as `cuda_gpu_kern_sum`, which lists each kernel that
ran and how many times. This answers "does this test reach that kernel?" without
instrumenting the code. Give `-o` a writable path: a test's working directory is not a
good place for the report. Use `--test_output=all` to see the summary.

Do not combine Nsight Systems or Nsight Compute with
[Compute Sanitizer](compute_sanitizer.md) in one run. They use overlapping CUDA
instrumentation interfaces, so run them as separate invocations.

## Profile kernels

```sh
bazel test \
    --run_under='@rules_cuda//tools/ncu --section LaunchStats --kernel-name regex:my_kernel' \
    //path/to:gpu_test
```

Nsight Compute reads GPU performance counters. Many systems restrict this to administrators
and report `ERR_NVGPUCTRPERM`; see NVIDIA's
[ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM) guidance. This is a
driver setting on the machine that runs the test, not something Bazel can change.

## Inspect device code

```sh
bazel run @rules_cuda//tools/cuobjdump -- --list-elf /absolute/path/to/binary
bazel run @rules_cuda//tools/cuobjdump -- --dump-resource-usage /absolute/path/to/binary
bazel run @rules_cuda//tools/cuobjdump -- --dump-sass /absolute/path/to/binary
bazel run @rules_cuda//tools/nvdisasm -- --print-code /absolute/path/to/file.cubin
```

`bazel run` starts in the runfiles tree, so pass absolute paths to files you built. Compare
the kernel names from `cuobjdump` with those from the `nsys` summary to find kernels that no
test launched.

## Configure the toolkit

For a local CUDA toolkit, use the [toolchain setup](../index.md#toolchain-detection). The
installation must contain `bin/cuobjdump`, `bin/nvdisasm`, `bin/nsys` and `bin/ncu`, together
with the Nsight directories those links point into. Only the tools you launch are required.
The local layout follows NVIDIA's redistributable archives; installs that keep Nsight outside
the toolkit directory are not supported.

For a hermetic toolkit, the components map to NVIDIA's `cuda_cuobjdump`, `cuda_nvdisasm`,
`nsight_systems` and `nsight_compute` redistributables. All four tools are opt-in and excluded when `components` is omitted.
Nsight archives can exceed a gigabyte, so enable only the tools you need.
Because an explicit list replaces the default, include every component your build needs:

```starlark
cuda.redist_json(
    name = "cuda_13_2_0",
    version = "13.2.0",
    platforms = ["linux-x86_64"],
    components = [
        "cccl", "crt", "cudart", "nvcc", "nvvm",
        "cuobjdump", "nvdisasm", "nsight_systems", "nsight_compute",
    ],
)
```

## Disk usage

Enabling a tool registers its repository; ordinary CUDA header consumers do not depend
on these tools. Selecting a launcher fetches its component. Explicitly selecting the
aggregate `@cuda//:cuda_all_files` also fetches all configured components, including tools.
NVIDIA's archives must be downloaded in full. After extraction, the Nsight Systems
repository removes its bundled installer copies (`.packages`). The launcher runfiles omit
Nsight Compute's GUI/docs and Nsight Systems' GUI/WebEngine resources. This reduces
sandbox and remote-execution inputs; pruning installers also reduces the extracted
repository size. Neither changes the full vendor archive retained in Bazel's repository cache.

Nsight Systems writes `.nsys-rep` captures; `--stats=true` also creates a SQLite export.
Use a short representative workload and select only the trace domains you need.
For CUDA-only inspection, `--sample=none --cpuctxsw=none` avoids unrelated CPU samples
and context-switch events. Keep reports in a dedicated temporary directory when you
only need the printed statistics:

```sh
report_dir="$(mktemp -d)"
trap 'rm -rf -- "$report_dir"' EXIT
bazel test --test_output=all \
    --run_under="@rules_cuda//tools/nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=true -o $report_dir/report" \
    //path/to:gpu_test
```

This example is for local execution. For sandboxed or remote tests, use a wrapper that
places retained reports in `TEST_UNDECLARED_OUTPUTS_DIR` and temporary files in
`TEST_TMPDIR`; a client-side `/tmp` path is not the remote worker's output directory.
Use a separate output path per test/shard/attempt to avoid collisions. The launchers
pass arguments through and leave report retention and cleanup to the caller.

## Execution requirements

The execution environment must provide a supported NVIDIA GPU and driver. As with
`--run_under` for any tool, this does not configure GPU scheduling, remote workers or sandbox
device access; use your existing GPU test execution configuration. Nsight Systems may also
need kernel settings such as `perf_event_paranoid` for CPU sampling.

The ordinary utility suite tests argument forwarding, quoting, exit-status propagation and
runfiles lookup with a fake tool, without CUDA or a GPU.
