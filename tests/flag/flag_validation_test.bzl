load("@bazel_skylib//lib:paths.bzl", "paths")
load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")

def _num_actions_test_impl(ctx):
    env = analysistest.begin(ctx)
    target_under_test = analysistest.target_under_test(env)
    actions = analysistest.target_actions(env)
    if ctx.attr.num_actions > 0:
        asserts.equals(env, ctx.attr.num_actions, len(actions))
    return analysistest.end(env)

num_actions_test = analysistest.make(
    _num_actions_test_impl,
    attrs = {
        "num_actions": attr.int(),
    },
)

def cuda_library_flag_test_impl(ctx):
    env = analysistest.begin(ctx)
    target_under_test = analysistest.target_under_test(env)
    actions = analysistest.target_actions(env)

    asserts.true(env, len(ctx.attr.contain_flags) + len(ctx.attr.not_contain_flags) > 0, "Invalid test config")

    def has_flag(cmd, single_flag):
        if (" " + single_flag + " ") in cmd:
            return True
        if cmd.endswith(" " + single_flag):
            return True
        return False

    has_matched_action = False
    has_name_match = True
    for action in actions:
        if ctx.attr.action_mnemonic == action.mnemonic:
            if ctx.attr.output_name != "":
                has_name_match = False
                for output in action.outputs.to_list():
                    has_name_match = has_name_match or output.basename == ctx.attr.output_name
                if not has_name_match:
                    continue

            has_matched_action = True
            cmd = " ".join(action.argv)
            for flag in ctx.attr.contain_flags:
                asserts.true(env, has_flag(cmd, flag), 'flag "{}" not in command line "{}"'.format(flag, cmd))
            for flag in ctx.attr.not_contain_flags:
                asserts.true(env, not has_flag(cmd, flag), 'flag "{}" in command line "{}"'.format(flag, cmd))

    msg = "" if has_name_match else ' has output named "{}"'.format(ctx.attr.output_name)
    asserts.true(env, has_matched_action, 'target "{}" do not have action with mnemonic "{}"'.format(
        str(target_under_test),
        ctx.attr.action_mnemonic,
    ) + msg)

    return analysistest.end(env)

def _rules_cuda_target(target):
    # https://github.com/bazelbuild/bazel/issues/19286#issuecomment-1684325913
    # must only apply to rules_cuda related labels when bzlmod is enabled
    is_bzlmod_enabled = str(Label("//:invalid")).startswith("@@")
    label_str = "@//" + target
    if is_bzlmod_enabled:
        return str(Label(label_str))
    else:
        return label_str

def _create_cuda_library_flag_test(*config_settings):
    merged_config_settings = {}
    for cs in config_settings:
        for k, v in cs.items():
            merged_config_settings[k] = v
    return analysistest.make(
        cuda_library_flag_test_impl,
        config_settings = merged_config_settings,
        attrs = {
            "action_mnemonic": attr.string(mandatory = True),
            "output_name": attr.string(),
            "contain_flags": attr.string_list(),
            "not_contain_flags": attr.string_list(),
        },
    )

# Public factory used by compiler-specific flag test packages. Keeping the
# assertion implementation here makes the nvcc and clang suites validate flags
# with identical matching semantics.
create_cuda_library_flag_test = _create_cuda_library_flag_test

cuda_library_flag_test = _create_cuda_library_flag_test({})

config_settings_dbg = {"//command_line_option:compilation_mode": "dbg"}
config_settings_fastbuild = {"//command_line_option:compilation_mode": "fastbuild"}
config_settings_opt = {"//command_line_option:compilation_mode": "opt"}

cuda_library_c_dbg_flag_test = _create_cuda_library_flag_test(config_settings_dbg)
cuda_library_c_fastbuild_flag_test = _create_cuda_library_flag_test(config_settings_fastbuild)
cuda_library_c_opt_flag_test = _create_cuda_library_flag_test(config_settings_opt)

static_link_msvcrt = {"//command_line_option:features": ["static_link_msvcrt"]}

cuda_library_c_dbg_static_msvcrt_flag_test = _create_cuda_library_flag_test(config_settings_dbg, static_link_msvcrt)
cuda_library_c_fastbuild_static_msvcrt_flag_test = _create_cuda_library_flag_test(config_settings_fastbuild, static_link_msvcrt)
cuda_library_c_opt_static_msvcrt_flag_test = _create_cuda_library_flag_test(config_settings_opt, static_link_msvcrt)

# NOTE: @rules_cuda//cuda:archs does not work
config_settings_sm61 = {_rules_cuda_target("cuda:archs"): "sm_61"}
config_settings_compute60 = {_rules_cuda_target("cuda:archs"): "compute_60"}
config_settings_compute60_sm61 = {_rules_cuda_target("cuda:archs"): "compute_60,sm_61"}
config_settings_compute61_sm61 = {_rules_cuda_target("cuda:archs"): "compute_61,sm_61"}
config_settings_sm90a = {_rules_cuda_target("cuda:archs"): "sm_90a"}
config_settings_sm90a_sm90 = {_rules_cuda_target("cuda:archs"): "sm_90a,sm_90"}
config_settings_sm100_sm100a = {_rules_cuda_target("cuda:archs"): "sm_100;sm_100a"}  # NOTE: two specs
config_settings_sm110_sm110a_sm110f = {_rules_cuda_target("cuda:archs"): "compute_110:sm_110,sm_110a,sm_110f"}

cuda_library_sm61_flag_test = _create_cuda_library_flag_test(config_settings_sm61)
cuda_library_sm90a_flag_test = _create_cuda_library_flag_test(config_settings_sm90a)
cuda_library_sm90a_sm90_flag_test = _create_cuda_library_flag_test(config_settings_sm90a_sm90)
cuda_library_sm100_sm100a_flag_test = _create_cuda_library_flag_test(config_settings_sm100_sm100a)
cuda_library_sm110_sm110a_sm110f_flag_test = _create_cuda_library_flag_test(config_settings_sm110_sm110a_sm110f)
cuda_library_compute60_flag_test = _create_cuda_library_flag_test(config_settings_compute60)
cuda_library_compute60_sm61_flag_test = _create_cuda_library_flag_test(config_settings_compute60_sm61)
cuda_library_compute61_sm61_flag_test = _create_cuda_library_flag_test(config_settings_compute61_sm61)

# Config settings for testing cpp opts propagation
config_settings_use_copts = {
    "//command_line_option:features": ["cuda_host_use_copts"],
    "//command_line_option:copt": ["-DRULES_CUDA_TEST_COPT_PROBE"],
}
config_settings_use_cxxopts = {
    "//command_line_option:features": ["cuda_host_use_cxxopts"],
    "//command_line_option:cxxopt": ["-DRULES_CUDA_TEST_CXXOPT_PROBE"],
}
config_settings_use_linkopts = {
    "//command_line_option:features": ["cuda_host_use_linkopts"],
    "//command_line_option:linkopt": ["-DRULES_CUDA_TEST_LINKOPT_PROBE"],
}
config_settings_copts_without_feature = {
    "//command_line_option:features": ["-cuda_host_use_copts"],
    "//command_line_option:copt": ["-DRULES_CUDA_TEST_COPT_PROBE"],
}
config_settings_cxxopts_without_feature = {
    "//command_line_option:features": ["-cuda_host_use_cxxopts"],
    "//command_line_option:cxxopt": ["-DRULES_CUDA_TEST_CXXOPT_PROBE"],
}
config_settings_linkopts_without_feature = {
    "//command_line_option:features": ["-cuda_host_use_linkopts"],
    "//command_line_option:linkopt": ["-DRULES_CUDA_TEST_LINKOPT_PROBE"],
}

cuda_library_use_copts_flag_test = _create_cuda_library_flag_test(config_settings_use_copts)
cuda_library_use_cxxopts_flag_test = _create_cuda_library_flag_test(config_settings_use_cxxopts)
cuda_library_use_linkopts_flag_test = _create_cuda_library_flag_test(config_settings_use_linkopts)
cuda_library_copts_without_feature_flag_test = _create_cuda_library_flag_test(config_settings_copts_without_feature)
cuda_library_cxxopts_without_feature_flag_test = _create_cuda_library_flag_test(config_settings_cxxopts_without_feature)
cuda_library_linkopts_without_feature_flag_test = _create_cuda_library_flag_test(config_settings_linkopts_without_feature)

# Config settings for testing external_include_paths feature
config_settings_external_include_paths = {
    "//command_line_option:features": ["external_include_paths"],
}
cuda_library_external_include_paths_flag_test = _create_cuda_library_flag_test(config_settings_external_include_paths)

# Config settings for testing sysroot from cc toolchain
config_settings_toolchain_resolution = {"//command_line_option:incompatible_enable_cc_toolchain_resolution": "1"}  # NOTE: this is required for bazel version < 7
config_settings_platform_sysroot_test = {"//command_line_option:platforms": _rules_cuda_target("tests/flag/testonly_toolchains:sysroot-test-platform")}
config_settings_platform_no_sysroot_test = {"//command_line_option:platforms": _rules_cuda_target("tests/flag/testonly_toolchains:no-sysroot-test-platform")}
config_settings_platform_copt_sysroot_test = {"//command_line_option:copt": ["--sysroot=/sysroot/from/copt"]}
cuda_library_platform_sysroot_flag_test = _create_cuda_library_flag_test(config_settings_platform_sysroot_test, config_settings_toolchain_resolution)
cuda_library_platform_no_sysroot_flag_test = _create_cuda_library_flag_test(config_settings_platform_no_sysroot_test, config_settings_toolchain_resolution)
cuda_library_platform_no_sysroot_but_copt_flag_test = _create_cuda_library_flag_test(config_settings_platform_no_sysroot_test, config_settings_platform_copt_sysroot_test)

def _relative_source_path_test_impl(ctx):
    env = analysistest.begin(ctx)
    compiles = [a for a in analysistest.target_actions(env) if a.mnemonic == "CudaCompile"]
    asserts.true(env, len(compiles) > 0, "no CudaCompile action")
    for action in compiles:
        argv = action.argv
        if "-c" not in argv:
            asserts.true(env, False, "no -c in the command line: {}".format(argv))
            continue
        source = argv[argv.index("-c") + 1]
        asserts.false(env, paths.is_absolute(source), "nvcc compiles an absolute path: " + source)
        expected = '--orig_src_path_name="' + source + '"'
        flags = [arg for arg in argv if arg.startswith("--orig_src_path_name=")]
        asserts.equals(env, [expected], flags)
        if len(flags) == 1:
            asserts.equals(env, "-Xcudafe", argv[argv.index(flags[0]) - 1])
    return analysistest.end(env)

# The original source path given to cudafe++ must be the same relative path that nvcc compiles.
cuda_library_relative_source_path_test = analysistest.make(
    _relative_source_path_test_impl,
    config_settings = {"//command_line_option:features": ["nvcc_relative_source_path"]},
)
