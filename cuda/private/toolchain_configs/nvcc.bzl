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
)
load("//cuda/private:toolchain_configs/utils.bzl", "collect_paths", "exec_path_separator", "nvcc_version_ge")

def _impl(ctx):
    artifact_name_patterns = [
        # artifact_name_pattern for object files
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.object_file,
            prefix = "",
            extension = ".o",
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.pic_object_file,
            prefix = "",
            extension = ".pic.o",
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.rdc_object_file,
            prefix = "",
            extension = ".rdc.o",
        ),
        artifact_name_pattern(
            category_name = ARTIFACT_CATEGORIES.rdc_pic_object_file,
            prefix = "",
            extension = ".rdc.pic.o",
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
    env_paths, _, cicc_dir, libdevice_dir = collect_paths(ctx, path_separator)

    env_sets_nvcc_profile = []
    if nvcc_version_ge(ctx, 13, 0):
        for k, v in {
            "CICC_PATH": cicc_dir,
            "NVVMIR_LIBRARY_DIR": libdevice_dir,
        }.items():
            if v != None:
                env_sets_nvcc_profile.append(
                    env_set(
                        actions = [ACTION_NAMES.cuda_compile],
                        env_entries = [env_entry(k, v)],
                    ),
                )

    nvcc_compile_env_feature = feature(
        name = "nvcc_compile_env",
        env_sets = [
            env_set(
                actions = [ACTION_NAMES.cuda_compile],
                env_entries = [env_entry("PATH", path_separator.join(env_paths))],
            ),
        ] + env_sets_nvcc_profile,
    )

    nvcc_device_link_env_feature = feature(
        name = "nvcc_device_link_env",
        env_sets = [
            env_set(
                actions = [ACTION_NAMES.device_link],
                env_entries = [env_entry("PATH", path_separator.join(env_paths))],
            ),
        ],
    )

    host_compiler_feature = feature(
        name = "host_compiler_path",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [flag_group(flags = ["-ccbin", "%{host_compiler}"])],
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
                                    flags = ["-gencode", "arch=compute_%{arch_specs.stage1_arch},code=compute_%{arch_specs.stage2_archs.arch}"],
                                ),
                                flag_group(
                                    expand_if_true = "arch_specs.stage2_archs.gpu",
                                    flags = ["-gencode", "arch=compute_%{arch_specs.stage1_arch},code=sm_%{arch_specs.stage2_archs.arch}"],
                                ),
                                flag_group(
                                    expand_if_true = "arch_specs.stage2_archs.lto",
                                    flags = ["-gencode", "arch=compute_%{arch_specs.stage1_arch},code=lto_%{arch_specs.stage2_archs.arch}"],
                                ),
                            ],
                        ),
                    ],
                ),
                flag_group(flags = ["-rdc=true"], expand_if_true = "use_rdc"),
            ]),
        ],
        implies = [
            "host_compiler_path",
            "include_paths",
            "defines",
            "host_defines",
            "compiler_input_flags",
            "compiler_output_flags",
            "nvcc_compile_env",
        ],
    )

    supports_compiler_device_link_feature = feature(name = "supports_compiler_device_link")

    cuda_device_link_action = action_config(
        action_name = ACTION_NAMES.device_link,
        flag_sets = [
            flag_set(flag_groups = [
                flag_group(flags = ["-dlink"]),
                flag_group(
                    iterate_over = "arch_specs",
                    flag_groups = [
                        flag_group(
                            iterate_over = "arch_specs.stage2_archs",
                            flag_groups = [
                                flag_group(
                                    expand_if_true = "arch_specs.stage2_archs.virtual",
                                    flags = ["-gencode", "arch=compute_%{arch_specs.stage1_arch},code=compute_%{arch_specs.stage2_archs.arch}"],
                                ),
                                flag_group(
                                    expand_if_true = "arch_specs.stage2_archs.gpu",
                                    flags = ["-gencode", "arch=compute_%{arch_specs.stage1_arch},code=sm_%{arch_specs.stage2_archs.arch}"],
                                ),
                                flag_group(
                                    expand_if_true = "arch_specs.stage2_archs.lto",
                                    flags = ["-gencode", "arch=compute_%{arch_specs.stage1_arch},code=sm_%{arch_specs.stage2_archs.arch}"],
                                ),
                            ],
                        ),
                    ],
                ),
                flag_group(flags = ["-dlto"], expand_if_true = "use_dlto"),
            ]),
        ],
        implies = [
            "host_compiler_path",
            # "linker_input_flags",
            "compiler_output_flags",
            "nvcc_device_link_env",
            "supports_compiler_device_link",
        ],
    )

    arch_native_feature = feature(
        name = "arch_native",
        enabled = False,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        expand_if_true = "use_arch_native",
                        flags = ["-arch=native"],
                    ),
                ],
            ),
        ],
    )

    arch_all_feature = feature(
        name = "arch_all",
        enabled = False,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-arch=all"],
                    ),
                ],
            ),
        ],
    )

    arch_all_major_feature = feature(
        name = "arch_all_major",
        enabled = False,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-arch=all-major"],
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
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(flags = ["-Xcompiler", "-fPIC"], expand_if_true = "use_pic"),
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
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["-I", "%{quote_include_paths}"],
                        iterate_over = "quote_include_paths",
                    ),
                    flag_group(
                        flags = ["-I", "%{include_paths}"],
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
                    ACTION_NAMES.device_link,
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

    compile_flags_feature = feature(
        name = "compile_flags",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                ],
                flag_groups = [
                    flag_group(
                        flags = ["%{compile_flags}"],
                        iterate_over = "compile_flags",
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
                        flags = ["-Xcompiler", "%{host_compile_flags}"],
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
                        flags = ["-Xcompiler", "%{toolchain_host_compile_flags}"],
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
                        flags = ["-Xcompiler", "%{cpp_copts}"],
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
                        flags = ["-Xcompiler", "%{cpp_cxxopts}"],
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
                        flags = ["-Xlinker", "%{cpp_linkopts}"],
                        iterate_over = "cpp_linkopts",
                    ),
                ],
            ),
        ],
    )

    dbg_feature = feature(
        name = "dbg",
        flag_sets = [
            flag_set(
                actions = [ACTION_NAMES.cuda_compile],
                flag_groups = [flag_group(flags = ["-O0", "-g"])],
            ),
        ],
        provides = ["compilation_mode"],
    )

    opt_feature = feature(
        name = "opt",
        flag_sets = [
            flag_set(
                actions = [ACTION_NAMES.cuda_compile],
                flag_groups = [flag_group(flags = [
                    "-Xcompiler",
                    "-g0",
                    "-O2",
                    "-DNDEBUG",
                    "-Xcompiler",
                    "-ffunction-sections",
                    "-Xcompiler",
                    "-fdata-sections",
                ] + (
                    # the default depends on the value of --device-debug (-G), so set it explicitly.
                    ["--dopt", "on"] if nvcc_version_ge(ctx, 11, 7) else []
                ))],
            ),
        ],
        provides = ["compilation_mode"],
    )

    fastbuild_feature = feature(
        name = "fastbuild",
        flag_sets = [
            flag_set(
                actions = [ACTION_NAMES.cuda_compile],
                flag_groups = [flag_group(flags = ["-O0", "-Xcompiler", "-g1"])],
            ),
        ],
        provides = ["compilation_mode"],
    )

    coverage_feature = feature(
        name = "coverage",
        env_sets = [
            env_set(
                actions = [ACTION_NAMES.cuda_compile],
                # Match Bazel's CppCompileAction: set PWD=/proc/self/cwd on Unix so gcc/clang
                # (including as nvcc's host compiler) embed /proc/self/cwd/... in .gcda paths
                # (expected by collect_coverage.sh's GCOV_PREFIX_STRIP=3) and in __llvm_covmap
                # source paths (stripped by collect_cc_coverage.sh's sed 's#/proc/self/cwd/##').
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
                        flags = ["-Xcompiler", "--coverage"],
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
                            "-Xcompiler",
                            "-fprofile-instr-generate",
                            "-Xcompiler",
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
                        flags = ["-Xcompiler", "--sysroot=%{sysroot}"],
                        expand_if_available = "sysroot",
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
                        flags = ["-Xptxas", "%{ptxas_flags}"],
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

    nvcc_allow_unsupported_compiler_feature = feature(
        name = "nvcc_allow_unsupported_compiler",
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [flag_group(flags = ["--allow-unsupported-compiler"])],
            ),
        ],
    )

    nvcc_relaxed_constexpr_feature = feature(
        name = "nvcc_relaxed_constexpr",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [flag_group(flags = ["--expt-relaxed-constexpr"])],
            ),
        ],
    )

    nvcc_extended_lambda_feature = feature(
        name = "nvcc_extended_lambda",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [flag_group(flags = ["--extended-lambda" if nvcc_version_ge(ctx, 10, 2) else "--expt-extended-lambda"])],
            ),
        ],
    )

    # NOTE: this only works on compiler newer than 12.9
    nvcc_fixed_random_seed_feature = feature(
        name = "nvcc_fixed_random_seed",
        enabled = True,
        flag_sets = [
            flag_set(
                actions = [
                    ACTION_NAMES.cuda_compile,
                    ACTION_NAMES.device_link,
                ],
                flag_groups = [flag_group(flags = ["--frandom-seed=%{output_file}"])],
            ),
        ] if nvcc_version_ge(ctx, 12, 9) else [],
    )

    # nvcc passes cudafe++ and cicc the source's absolute, symlink-resolved path as --orig_src_path_name, and
    # cudafe++/cicc hash it into the names of anonymous namespaces and static device symbols (and cicc uses it
    # for LLVM IR source_filename), so the object depends on where the workspace is checked out. nvcc appends
    # -Xcudafe options after its own flags and cudafe++/cicc use the last --orig_src_path_name they receive, so
    # this overrides it with the source's execroot-relative path.
    #
    # NOTE:
    # - Requires CUDA >= 11.5 (11.5.0); CUDA <= 11.4 does not recognize --orig_src_path_name and will fail.
    # - Both -Xcudafe and --orig_src_path_name are undocumented internal NVCC/cudafe++ flags with no stability
    #   guarantee across future CUDA releases, which is why this feature is intentionally disabled by default
    #   (opt-in) rather than enabled by default like nvcc_fixed_random_seed.
    # - The path value is wrapped in double quotes so nvcc neither splits it at commas nor lets the subcommand
    #   split paths containing spaces.
    nvcc_relative_source_path_feature = feature(
        name = "nvcc_relative_source_path",
        flag_sets = [
            flag_set(
                actions = [ACTION_NAMES.cuda_compile],
                flag_groups = [flag_group(flags = ["-Xcudafe", '--orig_src_path_name="%{source_file}"'])],
            ),
        ],
    )

    cuda_device_debug_feature = feature(
        name = "cuda_device_debug",
        flag_sets = [
            flag_set(
                actions = [ACTION_NAMES.cuda_compile],
                flag_groups = [flag_group(flags = ["--device-debug"])],
            ),
        ],
    )

    action_configs = [
        cuda_compile_action,
        cuda_device_link_action,
    ]

    features = [
        nvcc_compile_env_feature,
        nvcc_device_link_env_feature,
        arch_native_feature,
        arch_all_feature,
        arch_all_major_feature,
        pic_feature,
        host_compiler_feature,
        supports_compiler_device_link_feature,
        include_paths_feature,
        external_include_paths_feature,
        dbg_feature,
        opt_feature,
        fastbuild_feature,
        coverage_feature,
        gcc_coverage_map_format_feature,
        llvm_coverage_map_format_feature,
        defines_feature,
        host_defines_feature,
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
        nvcc_allow_unsupported_compiler_feature,
        nvcc_relaxed_constexpr_feature,
        nvcc_extended_lambda_feature,
        nvcc_fixed_random_seed_feature,
        nvcc_relative_source_path_feature,
        cuda_device_debug_feature,
    ]

    return [CudaToolchainConfigInfo(
        action_configs = action_configs,
        features = features,
        artifact_name_patterns = artifact_name_patterns,
        toolchain_identifier = ctx.attr.toolchain_identifier,
        cuda_toolkit = ctx.attr.cuda_toolkit,
    )]

cuda_toolchain_config = rule(
    doc = """This rule provides the predefined cuda toolchain configuration for NVCC with non MSVC as host compiler.""",
    implementation = _impl,
    attrs = {
        "cuda_toolkit": attr.label(mandatory = True, providers = [CudaToolkitInfo], doc = "A target that provides a `CudaToolkitInfo`."),
        "exec_path_separator": attr.string(values = ["", ":", ";"], doc = "PATH separator on the execution platform. Empty defaults to the Bazel client's separator for local execution."),
        "toolchain_identifier": attr.string(values = ["nvcc"], mandatory = True),
        "nvcc_version_major": attr.int(doc = "The CUDA Toolkit major version, e.g, 11 for 11.6"),
        "nvcc_version_minor": attr.int(doc = "The CUDA Toolkit minor version, e.g, 6 for 11.6"),
        "_cc_toolchain": attr.label(default = "@bazel_tools//tools/cpp:current_cc_toolchain"),  # legacy behaviour
    },
    provides = [CudaToolchainConfigInfo],
    toolchains = use_cpp_toolchain(),
    fragments = ["cpp"],
)
