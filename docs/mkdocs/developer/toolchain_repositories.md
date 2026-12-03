# CUDA repository hierarchy

| Configuration                   | `@cuda//toolchain`                                  | Implementations                      |
| ------------------------------- | --------------------------------------------------- | ------------------------------------ |
| Local CTK                       | Implementations and registrations                   | Inside `@cuda`                       |
| One `redist_json` release       | Versioned and default registrations                 | One `@cuda_toolchain_<version>` repo |
| Multiple `redist_json` releases | Registrations for every release; highest is default | One repo per release                 |

The [template README](https://github.com/bazel-contrib/rules_cuda/blob/main/cuda/private/templates/README.md)
shows the complete generated layouts. Redistribution facades have no `defs.bzl`;
version helpers belong to the component and implementation repositories.

## Component selection

For releases 12.8.1 and 13.0.1 declared on Linux x86_64 and SBSA, the public
facade selects the release first and delegates to that release's implementation
repository, which then selects the platform. Intermediate execution-platform and
ARM aliases are omitted.

```mermaid
flowchart TD
    cudanvcc["@cuda//:nvcc<br/>select(@rules_cuda//cuda:version)"]
    tc12["@cuda_toolchain_12_8_1//:nvcc"]
    tc13["@cuda_toolchain_13_0_1//:nvcc"]
    plat12["@cuda_nvcc_12_8_1//:nvcc<br/>platform aliases (12.8.1)"]
    plat13["@cuda_nvcc_13_0_1//:nvcc<br/>platform aliases (13.0.1)"]
    x64_12["@cuda_nvcc_linux_x86_64_12_8_1//:nvcc"]
    arm_12["@cuda_nvcc_linux_sbsa_12_8_1//:nvcc"]
    win_12["@rules_cuda//cuda/dummy:nvcc<br/>Windows not declared"]
    x64_13["@cuda_nvcc_linux_x86_64_13_0_1//:nvcc"]
    arm_13["@cuda_nvcc_linux_sbsa_13_0_1//:nvcc"]
    win_13["@rules_cuda//cuda/dummy:nvcc<br/>Windows not declared"]

    cudanvcc -- "12.8.1" --> tc12
    cudanvcc -- "13.0.1 or default" --> tc13
    tc12 --> plat12
    tc13 --> plat13
    plat12 -- "linux-x86_64" --> x64_12
    plat12 -- "linux-sbsa" --> arm_12
    plat12 -- "windows-x86_64" --> win_12
    plat13 -- "linux-x86_64" --> x64_13
    plat13 -- "linux-sbsa" --> arm_13
    plat13 -- "windows-x86_64" --> win_13
```

`nvcc` and `nvvm` follow the execution platform; libraries follow the target
platform. Because version selection happens before component lookup, targets
that move between components across major releases (such as `culibos_a` moving
from `cudart` to `culibos`, or `cicc`/`libdevice` moving from `nvcc` to `nvvm`
in CUDA 13) resolve to whichever component owns them in the selected release,
and fall back to `@rules_cuda//cuda/dummy` only when that release does not
provide the target at all. Lightweight `@cuda_<component>` facades (such as
`@cuda_cublas`) reuse the same per-version platform-alias repositories for
consumers that depend on an individual component directly.

## Toolchain selection

Generated BUILD excerpts (unrelated attributes omitted):

```starlark
# @cuda//toolchain/BUILD
config_setting(
    name = "toolkit_version_is_12_8_1",
    flag_values = {"@rules_cuda//cuda:version": "12.8.1"},
)
toolchain(
    name = "nvcc-linux-12_8_1-toolchain",
    target_settings = [
        "@rules_cuda//cuda:is_enabled",
        "@rules_cuda//cuda:compiler_is_nvcc",
        ":toolkit_version_is_12_8_1",
    ],
    toolchain = "@cuda_toolchain_12_8_1//toolchain:nvcc-linux",
    toolchain_type = "@rules_cuda//cuda:toolchain_type",
    # platform constraints and visibility omitted
)

# @cuda_toolchain_12_8_1//toolchain/BUILD
alias(name = "nvcc-linux", actual = "//toolchain/nvcc:nvcc-local", visibility = ["//visibility:private"])

# @cuda_toolchain_12_8_1//toolchain/nvcc/BUILD
cuda_toolchain(
    name = "nvcc-local",
    compiler_label = "@cuda_nvcc_12_8_1//:nvcc",
    toolchain_config = ":nvcc-local-config",
    # compiler_files omitted
)
```

With `--@rules_cuda//cuda:version=12.8.1 --@rules_cuda//cuda:compiler=nvcc`,
**analysis** selects this toolchain and resolves its compiler label through the
platform aliases. **Execution** runs that compiler; selection does not happen at
runtime. An unset version selects the highest declared release; an undeclared
version fails toolchain resolution when CUDA is enabled.
