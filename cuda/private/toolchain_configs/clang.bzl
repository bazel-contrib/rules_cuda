load("@bazel_skylib//lib:paths.bzl", "paths")
load("@bazel_tools//tools/cpp:toolchain_utils.bzl", "use_cpp_toolchain")
load("//cuda/private:action_names.bzl", "ACTION_NAMES")
load("//cuda/private:artifact_categories.bzl", "ARTIFACT_CATEGORIES")
load("//cuda/private:providers.bzl", "CudaToolchainConfigInfo", "CudaToolkitInfo")
load(
    "//cuda/private:toolchain_config_lib.bzl",
    "action_config",
    "artifact_name_pattern",
    "env_entry",
    "env_set",
    "feature",
    "feature_set",
    "flag_group",
    "flag_set",
    "with_feature_set",
)
load("//cuda/private:toolchain_configs/utils.bzl", "collect_paths", "exec_path_separator")

all_compile_actions = [
    ACTION_NAMES.cuda_compile,
]

all_link_actions = [
]

def _impl(ctx):
    # Prefer platform constraints over the legacy TARGET_CPU make variable.
    # Bazel 9+ no longer sets TARGET_CPU to values like x64_windows for all
    # configurations, which would otherwise mis-detect Windows and emit .o
    # instead of .obj for object artifacts.
    is_windows = ctx.target_platform_has_constraint(
        ctx.attr._windows_constraint[platform_common.ConstraintValueInfo],
    )

    obj_ext = ".obj" if is_windows else ".o"
    artifact_name_patterns = [
        # artifact_name_pattern for object files
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.object_file,
            prefix = "",
            extension = obj_ext,
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.pic_object_file,
            prefix = "",
            extension = ".pic" + obj_ext,
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.rdc_object_file,
            prefix = "",
            extension = ".rdc" + obj_ext,
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.rdc_pic_object_file,
            prefix = "",
            extension = ".rdc.pic" + obj_ext,
        ),
        # artifact_name_pattern for coverage data files
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.coverage_data_file,
            prefix = "",
            extension = ".gcno",
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.pic_coverage_data_file,
            prefix = "",
            extension = ".pic.gcno",
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.rdc_coverage_data_file,
            prefix = "",
            extension = ".rdc.gcno",
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.rdc_pic_coverage_data_file,
            prefix = "",
            extension = ".rdc.pic.gcno",
        ),
    ]

    path_separator = exec_path_separator(ctx)
    env_paths, env_includes, _, _ = collect_paths(ctx, path_separator)
    env_entry_include = [env_entry("INCLUDE", path_separator.join(env_includes))] if env_includes else []

    # Clang ships `cuda_wrappers/` headers (e.g. bits/shared_ptr_base.h) that
    # `#undef __noinline__` around libstdc++ headers, working around the
    # CUDA `host_defines.h` macro conflict with libstdc++'s use of
    # `__attribute__((__noinline__))`. They live under the clang resource
    # directory at `lib/clang/<v>/include/cuda_wrappers/`. Detect that path
    # from the cc_toolchain's built_in_include_directories.
    cuda_wrappers_dirs = []
    for d in env_includes:
        if "/lib/clang/" in d and d.endswith("/include"):
            cuda_wrappers_dirs.append(d + "/cuda_wrappers")

    clang_compile_env_feature = feature(
        name = "clang_compile_env",
        enabled = True,
        env_sets = [
            env_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                env_entries = [
                    env_entry("PATH", path_separator.join(env_paths)),
                ] + env_entry_include,
            ),
        ],
    )

    cuda_compile_action = action_config(
        action_name = ACTION_NAMES.cuda_compile,
        flag_sets = [
            flag_set(flag_groups = [
                flag_group(flags = ["-x", "cu"]),
                flag_group(
                    iterate_over = "arch_specs",
                    flag_groups = [
                        flag_group(
                            iterate_over = "arch_specs.stage2_archs",
                            flag_groups = [
                                flag_group(
                                    expand_if_true = "arch_specs.stage2_archs.virtual",
                                    flags = ["--cuda-gpu-arch=sm_%{arch_specs.stage2_archs.arch}"],
                                ),
                                flag_group(
                                    expand_if_true = "arch_specs.stage2_archs.gpu",
                                    flags = ["--cuda-gpu-arch=sm_%{arch_specs.stage2_archs.arch}"],
                                ),
                                flag_group(
                                    expand_if_true = "arch_specs.stage2_archs.lto",
                                    flags = ["--cuda-gpu-arch=sm_%{arch_specs.stage2_archs.arch}"],
                                ),
                            ],
                        ),
                    ],
                ),
                flag_group(flags = ["-fcuda-rdc"], expand_if_true = "use_rdc"),
            ]),
        ],
        implies = [
            # TODO:
            "compiler_input_flags",
            "compiler_output_flags",
            "ptxas_flags",
        ],
    )

    cuda_root = ctx.attr.cuda_toolkit[CudaToolkitInfo].path
    if (not cuda_root or cuda_root == "cuda-not-found") and ctx.attr.cuda_toolkit[CudaToolkitInfo].nvlink:
        # Fallback: infer CUDA root from nvlink location.
        cuda_root = paths.dirname(ctx.attr.cuda_toolkit[CudaToolkitInfo].nvlink.dirname)

    if cuda_root:
        # If cuda_root points at a tool, normalize to the component root.
        base = paths.basename(cuda_root)
        if base in ["nvcc", "nvcc.exe", "nvlink", "nvlink.exe", "ptxas", "ptxas.exe", "bin2c", "bin2c.exe", "fatbinary", "fatbinary.exe"]:
            cuda_root = paths.dirname(cuda_root)
        if paths.basename(cuda_root) == "bin":
            cuda_root = paths.dirname(cuda_root)
    cuda_path_feature = feature(
        name = "cuda_path",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [flag_group(flags = ["--cuda-path=" + cuda_root])],
            ),
        ],
    )

    supports_compiler_device_link_feature = feature(
        name = "supports_compiler_device_link",
        enabled = False,
    )

    supports_wrapper_device_link_feature = feature(
        name = "supports_wrapper_device_link",
        enabled = True,
        # see https://discourse.llvm.org/t/rfc-use-the-new-offloding-driver-for-cuda-and-hip-compilation-by-default/77468
        # and https://github.com/llvm/llvm-project/pull/122312
        # The binary format is no longer compatible with the NVIDIA compiler's RDC-mode support.
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [flag_group(flags = ["--no-offload-new-driver"])],
            ),
        ],
    )

    supports_pic_feature = feature(
        name = "supports_pic",
        enabled = True,
    )

    default_compile_flags_feature = feature(
        name = "default_compile_flags",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = all_compile_actions,
                flag_groups = ([
                    flag_group(
                        flags = [
                            "-U_FORTIFY_SOURCE",
                            "-fstack-protector",
                            "-Wall",
                            "-Wthread-safety",
                            "-Wself-assign",
                            "-Wunused-but-set-parameter",
                            "-Wno-free-nonheap-object",
                            "-fcolor-diagnostics",
                            "-fno-omit-frame-pointer",
                        ],
                    ),
                ]),
            ),
            flag_set(
                actions = all_compile_actions,
                flag_groups = ([
                    flag_group(
                        flags = ["-g"],
                    ),
                ]),
                with_features = [with_feature_set(features = ["dbg"])],
            ),
            flag_set(
                actions = all_compile_actions,
                flag_groups = ([
                    flag_group(
                        flags = [
                            "-g0",
                            "-O2",
                            "-D_FORTIFY_SOURCE=1",
                            "-DNDEBUG",
                            "-ffunction-sections",
                            "-fdata-sections",
                        ],
                    ),
                ]),
                with_features = [with_feature_set(features = ["opt"])],
            ),
        ],
    )

    dbg_feature = feature(name = "dbg")

    opt_feature = feature(name = "opt")

    coverage_feature = feature(
        name = "coverage",
        env_sets = [] if is_windows else [
            env_set(
                actions = [ACTION_NAMES.cuda_compile],
                # Match Bazel's CppCompileAction: set PWD=/proc/self/cwd on Unix so clang
                # embeds /proc/self/cwd/... in .gcda paths (expected by collect_coverage.sh's
                # GCOV_PREFIX_STRIP=3) and in __llvm_covmap source paths (stripped by
                # collect_cc_coverage.sh's sed 's#/proc/self/cwd/##').
                env_entries = [env_entry("PWD", "/proc/self/cwd")],
            ),
        ],
    )

    gcc_coverage_map_format_feature = feature(
        name = "gcc_coverage_map_format",
        provides = ["profile"],
        requires = [feature_set(features = ["coverage"])],
        flag_sets = [
            flag_set(
                actions = [ACTION_NAMES.cuda_compile],
                flag_groups = [
                    flag_group(
                        expand_if_available = "gcov_gcno_file",
                        flags = ["--coverage"],
                    ),
                ],
            ),
        ],
    )

    llvm_coverage_map_format_feature = feature(
        name = "llvm_coverage_map_format",
        provides = ["profile"],
        requires = [feature_set(features = ["coverage"])],
        flag_sets = [
            flag_set(
                actions = [ACTION_NAMES.cuda_compile],
                flag_groups = [
                    flag_group(
                        flags = [
                            "-fprofile-instr-generate",
                            "-fcoverage-mapping",
                        ],
                    ),
                ],
            ),
        ],
    )

    sysroot_feature = feature(
        name = "sysroot",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["--sysroot=%{sysroot}"],
                        expand_if_available = "sysroot",
                    ),
                ],
            ),
        ],
    )

    compile_flags_feature = feature(
        name = "compile_flags",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["%{compile_flags}"],
                        iterate_over = "compile_flags",
                        expand_if_available = "compile_flags",
                    ),
                ],
            ),
        ],
    )

    host_compile_flags_feature = feature(
        name = "host_compile_flags",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["%{host_compile_flags}"],
                        iterate_over = "host_compile_flags",
                    ),
                ],
            ),
        ],
    )

    host_toolchain_flags_feature = feature(
        name = "cuda_host_use_toolchain_flags",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["%{toolchain_host_compile_flags}"],
                        iterate_over = "toolchain_host_compile_flags",
                    ),
                ],
            ),
        ],
    )

    cuda_host_use_copts_feature = feature(
        name = "cuda_host_use_copts",
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["%{cpp_copts}"],
                        iterate_over = "cpp_copts",
                    ),
                ],
            ),
        ],
    )

    cuda_host_use_cxxopts_feature = feature(
        name = "cuda_host_use_cxxopts",
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["%{cpp_cxxopts}"],
                        iterate_over = "cpp_cxxopts",
                    ),
                ],
            ),
        ],
    )

    cuda_host_use_linkopts_feature = feature(
        name = "cuda_host_use_linkopts",
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["%{cpp_linkopts}"],
                        iterate_over = "cpp_linkopts",
                    ),
                ],
            ),
        ],
    )

    pic_feature = feature(
        name = "pic",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(flags = ["-fPIC"], expand_if_true = "use_pic"),
                ],
            ),
        ],
    )

    per_object_debug_info_feature = feature(
        name = "per_object_debug_info",
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-gsplit-dwarf", "-g"],
                        expand_if_available = "per_object_debug_info_file",
                    ),
                ],
            ),
        ],
    )

    defines_feature = feature(
        name = "defines",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-D%{defines}"],
                        iterate_over = "defines",
                    ),
                ],
            ),
        ],
    )

    host_defines_feature = feature(
        name = "host_defines",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-D%{host_defines}"],
                        iterate_over = "host_defines",
                    ),
                ],
            ),
        ],
    )

    random_seed_feature = feature(
        name = "random_seed",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-frandom-seed=%{output_file}"],
                        expand_if_available = "output_file",
                    ),
                ],
            ),
        ],
    )

    includes_feature = feature(
        name = "includes",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-include", "%{includes}"],
                        iterate_over = "includes",
                        expand_if_available = "includes",
                    ),
                ],
            ),
        ],
    )

    include_paths_feature = feature(
        name = "include_paths",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-iquote", "%{quote_include_paths}"],
                        iterate_over = "quote_include_paths",
                    ),
                    flag_group(
                        flags = ["-I%{include_paths}"],
                        iterate_over = "include_paths",
                    ),
                    flag_group(
                        flags = ["-isystem", "%{system_include_paths}"],
                        iterate_over = "system_include_paths",
                    ),
                ],
            ),
        ],
    )

    external_include_paths_feature = feature(
        name = "external_include_paths",
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-isystem", "%{external_include_paths}"],
                        iterate_over = "external_include_paths",
                        expand_if_available = "external_include_paths",
                    ),
                ],
            ),
        ],
    )

    strip_debug_symbols_feature = feature(
        name = "strip_debug_symbols",
        flag_sets = [
            flag_set(
                actions = all_link_actions,
                flag_groups = [
                    flag_group(
                        flags = ["-Wl,-S"],
                        expand_if_available = "strip_debug_symbols",
                    ),
                ],
            ),
        ],
    )

    dependency_file_feature = feature(
        name = "dependency_file",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-MD", "-MF", "%{dependency_file}"],
                        expand_if_available = "dependency_file",
                    ),
                ],
            ),
        ],
    )

    ptxas_flags_feature = feature(
        name = "ptxas_flags",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-Xcuda-ptxas", "%{ptxas_flags}"],
                        iterate_over = "ptxas_flags",
                    ),
                ],
            ),
        ],
    )

    compiler_input_flags_feature = feature(
        name = "compiler_input_flags",
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [flag_group(flags = ["-c", "%{source_file}"])],
            ),
        ],
    )

    compiler_output_flags_feature = feature(
        name = "compiler_output_flags",
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [flag_group(flags = ["-o", "%{output_file}"])],
            ),
        ],
    )

    action_configs = [
        cuda_compile_action,
    ]

    cuda_wrappers_include_feature = feature(
        name = "cuda_wrappers_include",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [ACTION_NAMES.cuda_compile],
                # Emit these as `-isystem` (not `-idirafter`) so the wrappers
                # land ahead of the libstdc++ headers that a hermetic
                # toolchain injects via `-cxx-isystem`. Clang's include search
                # merges all system-tier groups in argument order: `-isystem`
                # (System) precedes `-cxx-isystem` (CXXSystem), which precedes
                # the `-internal-isystem` cuda_wrappers entry clang's CUDA
                # driver adds automatically. That automatic entry therefore
                # sorts *after* the C++ stdlib and never intercepts headers
                # like bits/shared_ptr_base.h via `#include_next`. Adding the
                # same dir as `-isystem` here reorders it ahead of the stdlib;
                # clang dedups the now-redundant `-internal-isystem` copy
                # (RemoveDuplicates keeps the earlier occurrence), so this is
                # safe even when the driver also adds it. Note `-idirafter`
                # would not work: it lands in the `After` group, searched last,
                # behind the C++ stdlib.
                flag_groups = [
                    flag_group(flags = ["-isystem", d])
                    for d in cuda_wrappers_dirs
                ],
            ),
        ] if cuda_wrappers_dirs else [],
    )

    features = [
        clang_compile_env_feature,
        cuda_wrappers_include_feature,
        cuda_path_feature,
        supports_compiler_device_link_feature,
        supports_wrapper_device_link_feature,
        dependency_file_feature,
        random_seed_feature,
        per_object_debug_info_feature,
        defines_feature,
        host_defines_feature,
        includes_feature,
        include_paths_feature,
        external_include_paths_feature,
        strip_debug_symbols_feature,
        default_compile_flags_feature,
        dbg_feature,
        opt_feature,
        coverage_feature,
        gcc_coverage_map_format_feature,
        llvm_coverage_map_format_feature,
        compile_flags_feature,
        host_compile_flags_feature,
        host_toolchain_flags_feature,
        cuda_host_use_copts_feature,
        cuda_host_use_cxxopts_feature,
        cuda_host_use_linkopts_feature,
        sysroot_feature,
        ptxas_flags_feature,
        compiler_input_flags_feature,
        compiler_output_flags_feature,
    ]

    if not is_windows:
        features.extend([
            pic_feature,
            supports_pic_feature,
        ])

    return [CudaToolchainConfigInfo(
        action_configs = action_configs,
        features = features,
        artifact_name_patterns = artifact_name_patterns,
        toolchain_identifier = ctx.attr.toolchain_identifier,
        cuda_toolkit = ctx.attr.cuda_toolkit,
    )]

cuda_toolchain_config = rule(
    doc = """This rule provides the predefined cuda toolchain configuration for Clang.""",
    implementation = _impl,
    attrs = {
        "cuda_toolkit": attr.label(mandatory = True, providers = [CudaToolkitInfo], doc = "A target that provides a `CudaToolkitInfo`."),
        "exec_path_separator": attr.string(values = ["", ":", ";"], doc = "PATH separator on the execution platform. Empty defaults to the Bazel client's separator for local execution."),
        "toolchain_identifier": attr.string(values = ["clang"], mandatory = True),
        "_cc_toolchain": attr.label(default = "@bazel_tools//tools/cpp:current_cc_toolchain"),  # legacy behaviour
        "_windows_constraint": attr.label(default = "@platforms//os:windows"),
    },
    provides = [CudaToolchainConfigInfo],
    toolchains = use_cpp_toolchain(),
    fragments = ["cpp"],
)
