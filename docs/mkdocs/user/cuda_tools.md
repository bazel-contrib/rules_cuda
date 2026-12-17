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
| `@rules_cuda//tools/ncu:sudo`  | Nsight Compute | Explicit local profiling through sudo   |
| `@rules_cuda//tools/cuobjdump` | `cuobjdump`    | List and dump embedded device code      |
| `@rules_cuda//tools/nvdisasm`  | `nvdisasm`     | Disassemble a cubin                     |

Each launcher passes its arguments through to the tool. For child-process profiling,
pass `--target-processes all` to `ncu` explicitly. `cuobjdump` also
includes `nvdisasm` on its runtime search path because dumping SASS invokes it.

## Trace the kernels a test launches

```sh
bazel test --cache_test_results=no --test_output=all \
    --run_under='@rules_cuda//tools/nsys profile --trace=cuda --stats=true --force-overwrite=true -o /tmp/report' \
    //path/to:gpu_test
```

`--stats=true` prints summaries such as `cuda_gpu_kern_sum`, which lists each kernel that
ran and how many times. This answers "does this test reach that kernel?" without
instrumenting the code. Give each concurrent test/run a distinct report prefix.
Give `-o` a writable path: a test's working directory is not a
good place for the report. Use `--test_output=all` to see the summary.

Do not combine Nsight Systems or Nsight Compute with
[Compute Sanitizer](compute_sanitizer.md) in one run. They use overlapping CUDA
instrumentation interfaces, so run them as separate invocations.

## Select the workload process

Whole-process traces can include model preparation, autotuning and other GPU work
before the application starts processing inputs. Attribute kernels to their process
and measurement phase before selecting a hotspot. For example, a kernel in an engine
builder may never execute in the application's inference process.

When the test launches a separate GPU worker, restrict NCU collection to that worker's
executable name as well as the kernel:

```sh
bazel test --cache_test_results=no --test_output=all \
    --run_under='@rules_cuda//tools/ncu --target-processes all --target-processes-filter my_gpu_worker --kernel-name regex:my_kernel --launch-skip 10 --launch-count 3 --set basic' \
    //path/to:gpu_test
```

Replace `my_gpu_worker` with the executable name observed in the trace. The launcher
passes these filters through; it does not infer the workload process. Skipping launches
can avoid some setup work, but does not by itself establish a steady-state region.

## Profile kernels

The test process must already have permission to read GPU performance counters on
its execution machine. `--run_under` selects the profiler; it does not grant that
permission. With counter access configured, run:

```sh
bazel test --cache_test_results=no --test_output=all \
    --run_under='@rules_cuda//tools/ncu --target-processes all --set basic --kernel-name regex:my_kernel' \
    //path/to:gpu_test
```

`--set basic` collects hardware metrics; `--section LaunchStats` requests launch
statistics instead. Many systems restrict counter access to administrators and report
`ERR_NVGPUCTRPERM`; see NVIDIA's
[ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM) guidance. This is a
permission requirement on the machine that runs the test, not something these rules
change. A permission-denied run is a failed profiling attempt, even if the application's
own checks pass.

For an interactive local run on a restricted machine, use the explicit sudo wrapper.
Bazel builds as your normal user; only the profiler and application run through sudo:

```sh
bazel run \
    --run_under='@rules_cuda//tools/ncu:sudo --set basic --kernel-name regex:my_kernel' \
    //path/to:gpu_binary
```

This keeps the GPU binary as the Bazel target and can prompt for authentication.
The ordinary `ncu` target never invokes sudo, including after a permission error.
Both variants preserve the profiler's exit code and pass its options through unchanged.

For local test actions, sudo must be authorized noninteractively in the test's actual
execution context, including permission to preserve its environment. Disable sandboxed
and remote test execution for this explicit elevated run:

```sh
bazel test --strategy=TestRunner=local --cache_test_results=no --test_output=all \
    --run_under='@rules_cuda//tools/ncu:sudo --set basic --kernel-name regex:my_kernel' \
    //path/to:gpu_test
```

The wrapper uses `sudo -E` to request the Bazel test/runfiles environment and adds
`-n` when `TEST_SRCDIR` identifies a test process. Authentication or policy failures
fail the test instead of prompting. A terminal's cached sudo authorization may not be
available to Bazel test processes. Sudo's environment filtering, including removal of
loader variables, still applies.

When authorization is tied to your terminal, generate a launcher and execute it from
that terminal. This also works with a Bazel test target and retains its test environment:

```sh
profile_dir="$(mktemp -d)"
bazel run --script_path="$profile_dir/run.sh" \
    --run_under="@rules_cuda//tools/ncu:sudo --target-processes all --set basic --export $profile_dir/kernels" \
    //path/to:gpu_test
sudo -v
"$profile_dir/run.sh"
```

Generating the script builds without executing the test. Running it executes the test
locally, without using Bazel's test-result cache. The directory retains the script and
report; remove it after use. Sudo policy must still permit the requested environment.

The application also runs with elevated credentials. Its engine/cache/lock paths can
conflict with files from ordinary runs, even when the report path is unique. Use
application-supported per-run paths for those files and restore ownership of the
outputs you need afterward. The profiler's `--export` option isolates its report, not
the application's caches. Do not delete a shared lock or change filesystem protection
policy to make a profiling run proceed.

Use your project's usual CUDA architecture and build flags. The `:sudo` wrapper is
an explicit local convenience, not a way to provision worker privileges. For CI or
remote execution, configure counter access on the worker and use the ordinary `ncu`
target; a sudo prompt on the client cannot grant permissions to a remote test.

## Read an existing kernel report

Report import runs without GPU counter access or sudo:

```sh
bazel run @rules_cuda//tools/ncu -- \
    --import /absolute/path/to/kernels.ncu-rep --page raw --csv > metrics.csv
```

Import mode rejects profiling-only options such as `--target-processes`; the launcher
does not inject them. CSV layout and metric units depend on the Nsight Compute version,
so inspect the header and units when parsing it. Raw CSV can use one kernel per row
with metrics as columns and a separate units row, rather than one metric per row.
Validate the requested numeric counters for each captured launch; a nonempty CSV is
not sufficient. Keep the original report so it can be re-exported without recollection.
Check the profiler's exit status and
that the report contains the intended kernels; application success alone does not
establish that counters were collected.

For short diagnostic captures, restrict kernel names and use `--launch-count` to bound
collection. Replay adds overhead, so do not treat instrumented application latency as
normal throughput. Record the selected `--cache-control` and `--clock-control` settings
when comparing results; cache reuse and GPU clock changes can affect the comparison.

## Replay and completion checks

Kernel replay can change timing and interactions with asynchronous producers or IPC.
Compare failures with an ordinary run before attributing them to application memory
handling. Application replay can help investigate replay sensitivity, but requires
repeatable execution and kernel matching; it is not a general fix for nondeterministic
workloads. Check the installed tool's supported replay options.

Bazel's test timeout includes application setup, collection and report flushing. Allow
for profiler overhead, or prepare expensive inputs before starting the capture. A
forced shutdown and a partial report do not establish successful profiling. Conversely,
an application can exit zero while NCU reports that no kernels matched. Require the
application's own completion checks, a report containing the intended kernels and the
requested counters. Preserve logs and actual exit codes for unsuccessful attempts.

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
with the Nsight directories those links point into. Only the tools you launch and their dependencies are required.
The local layout follows NVIDIA's redistributable archives; installs that keep Nsight outside
the toolkit directory are not supported.

For a hermetic toolkit, the components map to NVIDIA's `cuda_cuobjdump`, `cuda_nvdisasm`,
`nsight_systems` and `nsight_compute` redistributables. All four tools are opt-in and excluded when `components` is omitted.
`cuobjdump` requires both the `cuobjdump` and `nvdisasm` components.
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
Keep the original `.nsys-rep` when retaining evidence. SQLite exports can be regenerated
from it; after validating an analysis, remove unneeded exports to reduce disk use.
The launcher does not delete user reports or their derived analysis files.

Use a short representative workload and select only the trace domains you need.
For CUDA-only inspection, `--sample=none --cpuctxsw=none` avoids unrelated CPU samples
and context-switch events. Keep reports in a dedicated temporary directory when you
only need the printed statistics:

```sh
report_dir="$(mktemp -d)"
trap 'rm -rf -- "$report_dir"' EXIT
bazel test --cache_test_results=no --test_output=all \
    --run_under="@rules_cuda//tools/nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=true -o $report_dir/report" \
    //path/to:gpu_test
```

For sandboxed or remote tests, Nsight Systems can expand the worker's output directory
itself. Bazel retains these reports as undeclared test outputs:

```sh
bazel test --cache_test_results=no --test_output=all \
    --run_under='@rules_cuda//tools/nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=true -o /%q{TEST_UNDECLARED_OUTPUTS_DIR}/report' \
    //path/to:gpu_test
```

The leading `/` makes the path absolute before substitution (the expanded Linux path
starts with `//`, which is valid here). Without it, some versions resolve the macro
relative to the test working directory and fall back to `/tmp`.
The `%q{ENV_VAR}` substitution is performed by Nsight Systems on the worker, rather
than by your shell on the client. See the [Nsight Systems output option](https://docs.nvidia.com/nsight-systems/UserGuide/).
For other report layouts, use a wrapper that places retained reports in
`TEST_UNDECLARED_OUTPUTS_DIR` and temporary files in `TEST_TMPDIR`.
Use separate output paths per test/shard/attempt to avoid collisions. The launchers
leave report retention and cleanup to the caller.

## Cross compilation and remote execution

A profiler must match the CPU architecture of the machine **running the test**.
The CUDA compiler may run on a different execution platform. With Bazel 9's default
`--incompatible_bazel_test_exec_run_under`, `bazel test --run_under` builds the launcher
and its runtime dependencies for the test execution platform. `bazel run` instead uses
the target configuration. Configure both architectures in `cuda.redist_json.platforms`
and register the execution platforms and cross compiler appropriate to your workers.

For example, an x86 build worker can compile an ARM GPU test while its `--run_under`
profiler resolves to the ARM toolkit on a GPU worker. Setting CUDA's
`--@rules_cuda//cuda:exec_platform=linux-x86_64` pins the compiler components; it does
not replace the test's execution-platform CPU constraint. Worker scheduling properties
alone do not change Bazel's platform CPU constraints.

The optional [`tests/integration/profiling_tools`](https://github.com/bazel-contrib/rules_cuda/tree/main/tests/integration/profiling_tools)
workspace contains a real kernel fixture and separate x86/ARM test execution targets.
It keeps device constraints on the test action, allowing compile/link actions to stay
on the compiler execution platform. It is manual because it requires a real GPU,
driver, and profiling permissions.

## Execution requirements

The execution environment must provide a supported NVIDIA GPU and driver. As with
`--run_under` for any tool, this does not configure GPU scheduling, remote workers or sandbox
device access; use your existing GPU test execution configuration. Nsight Systems may also
need kernel settings such as `perf_event_paranoid` for CPU sampling.

The ordinary utility suite tests argument forwarding, quoting, exit-status propagation and
runfiles lookup with a fake tool, without CUDA or a GPU.
