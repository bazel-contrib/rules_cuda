"""Analysis tests for coverage support in cuda_library and cuda_objects."""

load("@bazel_skylib//lib:paths.bzl", "paths")
load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")

# Bazel 7.x legacy: WORKSPACE vs Bzlmod label formatting.
def _rules_cuda_target(target):
    is_bzlmod_enabled = str(Label("//:invalid")).startswith("@@")
    label_str = "@//" + target
    if is_bzlmod_enabled:
        return str(Label(label_str))
    return label_str

_COVERAGE = {
    "//command_line_option:collect_code_coverage": True,
    "//command_line_option:instrumentation_filter": "/tests/coverage[/:]",
}

_COVERAGE_CLANG = dict(_COVERAGE, **{
    _rules_cuda_target("cuda:compiler"): "clang",
})

_COVERAGE_FORCE_PIC = dict(_COVERAGE, **{
    "//command_line_option:force_pic": True,
})

_COVERAGE_OPT_NOPIC = dict(_COVERAGE, **{
    "//command_line_option:compilation_mode": "opt",
    "//command_line_option:features": ["-prefer_pic_for_opt_binaries"],
})

_COVERAGE_DISABLED = {
    "//command_line_option:collect_code_coverage": False,
}

_COVERAGE_UNMATCHED = {
    "//command_line_option:collect_code_coverage": True,
    "//command_line_option:instrumentation_filter": "^//nonexistent_package_for_coverage_test[/:]",
}

_COVERAGE_DEP_ONLY = {
    "//command_line_option:collect_code_coverage": True,
    "//command_line_option:instrumentation_filter": "^//tests/coverage:header_dep$",
}

_COVERAGE_GCC_MAP_FORMAT = dict(_COVERAGE, **{
    "//command_line_option:platforms": _rules_cuda_target("tests/flag/testonly_toolchains:no-sysroot-test-platform"),
})

# Bazel 7.x legacy: Bazel 7 forbids transitioning on --experimental_use_llvm_covmap in analysistest.
_COVERAGE_LLVM_COVMAP = dict(_COVERAGE_GCC_MAP_FORMAT, **{
    "//command_line_option:features": [
        "llvm_coverage_map_format",
        "-gcc_coverage_map_format",
    ],
})

_COVERAGE_LLVM_COVMAP_EXPLICIT = dict(_COVERAGE, **{
    "//command_line_option:features": ["llvm_coverage_map_format"],
})

_COVERAGE_LLVM_COVMAP_CLANG = dict(_COVERAGE_CLANG, **{
    "//command_line_option:features": ["llvm_coverage_map_format"],
})

_COVERAGE_FEATURE_DISABLED = dict(_COVERAGE, **{
    "//command_line_option:features": ["-coverage"],
})

def _compile_actions(env):
    return [a for a in analysistest.target_actions(env) if a.mnemonic == "CudaCompile"]

def _dlink_actions(env):
    return [a for a in analysistest.target_actions(env) if a.mnemonic == "CudaDeviceLink"]

def _is_wrapper_dlink_compile(action):
    return any(["_dlink" in f.path for f in action.outputs.to_list()])

def _obj_outputs(action):
    return [f for f in action.outputs.to_list() if f.basename.endswith(".o") or f.basename.endswith(".obj")]

def _gcno_outputs(action):
    return [f for f in action.outputs.to_list() if f.basename.endswith(".gcno")]

def _assert_no_keep(env, action):
    asserts.false(env, "--keep" in action.argv, "unexpected --keep in {}".format(action.argv))
    asserts.false(env, "--keep-dir" in action.argv, "unexpected --keep-dir in {}".format(action.argv))
    keep_outputs = [f for f in action.outputs.to_list() if f.basename.endswith(".keep")]
    asserts.equals(env, [], keep_outputs)

def _assert_no_coverage_flags(env, action):
    for flag in ("--coverage", "-ftest-coverage", "-fprofile-arcs", "-fprofile-instr-generate", "-fcoverage-mapping"):
        asserts.false(env, flag in action.argv, "unexpected {} in {}".format(flag, action.argv))

def _assert_explicit_gcno(env, action):
    _assert_no_keep(env, action)
    asserts.equals(env, "/proc/self/cwd", action.env.get("PWD"))
    objs = _obj_outputs(action)
    gcnos = _gcno_outputs(action)
    asserts.equals(env, 1, len(objs))
    asserts.equals(env, 1, len(gcnos))
    if objs and gcnos:
        expected = paths.replace_extension(objs[0].path, ".gcno")
        asserts.equals(env, expected, gcnos[0].path)

def _assert_no_gcno(env, action):
    _assert_no_keep(env, action)
    asserts.equals(env, [], _gcno_outputs(action))

def _assert_instrumented_info(env, target, expected_sources, expected_metadata_basenames = None, expected_metadata_paths = None):
    info = target[InstrumentedFilesInfo]
    asserts.equals(
        env,
        sorted(expected_sources),
        sorted([f.basename for f in info.instrumented_files.to_list()]),
    )
    if expected_metadata_paths != None:
        asserts.equals(
            env,
            sorted(expected_metadata_paths),
            sorted([f.path for f in info.metadata_files.to_list()]),
        )
    if expected_metadata_basenames != None:
        asserts.equals(
            env,
            sorted(expected_metadata_basenames),
            sorted([f.basename for f in info.metadata_files.to_list()]),
        )

def _coverage_library_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    source_compiles = [a for a in actions if not _is_wrapper_dlink_compile(a)]
    wrapper_dlink_compiles = [a for a in actions if _is_wrapper_dlink_compile(a)]
    asserts.true(env, len(source_compiles) > 0, "no source CudaCompile actions")

    gcno_paths = []
    for action in source_compiles:
        asserts.true(env, "--coverage" in action.argv, "--coverage missing from {}".format(action.argv))
        _assert_explicit_gcno(env, action)
        gcno_paths.extend([f.path for f in _gcno_outputs(action)])

    for action in wrapper_dlink_compiles + _dlink_actions(env):
        asserts.equals(env, None, action.env.get("PWD"))
        _assert_no_gcno(env, action)
        _assert_no_coverage_flags(env, action)

    target = analysistest.target_under_test(env)
    expected_metadata = ctx.attr.expected_metadata_basenames
    if expected_metadata:
        _assert_instrumented_info(
            env,
            target,
            expected_sources = ctx.attr.expected_sources,
            expected_metadata_basenames = expected_metadata,
        )
    else:
        _assert_instrumented_info(
            env,
            target,
            expected_sources = ctx.attr.expected_sources,
            expected_metadata_paths = gcno_paths,
        )
    return analysistest.end(env)

_COMMON_LIBRARY_ATTRS = {
    "expected_sources": attr.string_list(default = ["kernel.cu", "kernel.cuh"]),
    "expected_metadata_basenames": attr.string_list(),
}

coverage_library_nvcc_test = analysistest.make(
    _coverage_library_test_impl,
    config_settings = _COVERAGE,
    attrs = _COMMON_LIBRARY_ATTRS,
)

coverage_library_clang_test = analysistest.make(
    _coverage_library_test_impl,
    config_settings = _COVERAGE_CLANG,
    attrs = _COMMON_LIBRARY_ATTRS,
)

coverage_force_pic_test = analysistest.make(
    _coverage_library_test_impl,
    config_settings = _COVERAGE_FORCE_PIC,
    attrs = _COMMON_LIBRARY_ATTRS,
)

coverage_opt_nopic_test = analysistest.make(
    _coverage_library_test_impl,
    config_settings = _COVERAGE_OPT_NOPIC,
    attrs = _COMMON_LIBRARY_ATTRS,
)

def _coverage_objects_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.equals(env, 4, len(actions))
    for action in actions:
        _assert_explicit_gcno(env, action)
    _assert_instrumented_info(
        env,
        analysistest.target_under_test(env),
        expected_sources = ["helper.cu", "helper.cuh"],
        expected_metadata_paths = [],
    )
    return analysistest.end(env)

coverage_objects_test = analysistest.make(
    _coverage_objects_test_impl,
    config_settings = _COVERAGE,
)

def _coverage_library_with_objects_test_impl(ctx):
    env = analysistest.begin(ctx)
    target = analysistest.target_under_test(env)
    _assert_instrumented_info(
        env,
        target,
        expected_sources = ctx.attr.expected_sources,
        expected_metadata_basenames = ctx.attr.expected_metadata_basenames,
    )
    return analysistest.end(env)

coverage_library_with_objects_test = analysistest.make(
    _coverage_library_with_objects_test_impl,
    config_settings = _COVERAGE,
    attrs = _COMMON_LIBRARY_ATTRS,
)

def _coverage_off_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.true(env, len(actions) > 0, "no CudaCompile actions")
    for action in actions:
        asserts.equals(env, None, action.env.get("PWD"))
        _assert_no_gcno(env, action)
        _assert_no_coverage_flags(env, action)
    _assert_instrumented_info(
        env,
        analysistest.target_under_test(env),
        expected_sources = ctx.attr.expected_sources,
        expected_metadata_paths = [],
    )
    return analysistest.end(env)

_COVERAGE_OFF_ATTRS = {
    "expected_sources": attr.string_list(),
}

coverage_disabled_test = analysistest.make(
    _coverage_off_test_impl,
    config_settings = _COVERAGE_DISABLED,
    attrs = _COVERAGE_OFF_ATTRS,
)

coverage_unmatched_filter_test = analysistest.make(
    _coverage_off_test_impl,
    config_settings = _COVERAGE_UNMATCHED,
    attrs = _COVERAGE_OFF_ATTRS,
)

coverage_feature_disabled_test = analysistest.make(
    _coverage_off_test_impl,
    config_settings = _COVERAGE_FEATURE_DISABLED,
    attrs = _COVERAGE_OFF_ATTRS,
)

def _coverage_dep_only_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.true(env, len(actions) > 0, "no CudaCompile actions")
    for action in actions:
        _assert_explicit_gcno(env, action)
    _assert_instrumented_info(
        env,
        analysistest.target_under_test(env),
        expected_sources = ["dep_header.h"],
        expected_metadata_basenames = ["kernel.pic.gcno"],
    )
    return analysistest.end(env)

coverage_dep_only_test = analysistest.make(
    _coverage_dep_only_test_impl,
    config_settings = _COVERAGE_DEP_ONLY,
)

def _coverage_gcc_map_format_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.true(env, len(actions) > 0, "no CudaCompile actions")
    for action in actions:
        asserts.true(env, "--coverage" in action.argv, "--coverage missing from {}".format(action.argv))
        _assert_explicit_gcno(env, action)
    _assert_instrumented_info(
        env,
        analysistest.target_under_test(env),
        expected_sources = ["kernel.cu", "kernel.cuh"],
        expected_metadata_basenames = ["kernel.gcno"],
    )
    return analysistest.end(env)

coverage_gcc_map_format_test = analysistest.make(
    _coverage_gcc_map_format_test_impl,
    config_settings = _COVERAGE_GCC_MAP_FORMAT,
)

def _coverage_llvm_covmap_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    source_compiles = [a for a in actions if not _is_wrapper_dlink_compile(a)]
    wrapper_dlink_compiles = [a for a in actions if _is_wrapper_dlink_compile(a)]
    asserts.true(env, len(source_compiles) > 0, "no source CudaCompile actions")
    for action in source_compiles:
        asserts.true(env, "-fprofile-instr-generate" in action.argv, "-fprofile-instr-generate missing from {}".format(action.argv))
        asserts.true(env, "-fcoverage-mapping" in action.argv, "-fcoverage-mapping missing from {}".format(action.argv))
        asserts.false(env, "--coverage" in action.argv, "unexpected --coverage in {}".format(action.argv))
        asserts.equals(env, "/proc/self/cwd", action.env.get("PWD"))
        _assert_no_gcno(env, action)
    for action in wrapper_dlink_compiles + _dlink_actions(env):
        asserts.equals(env, None, action.env.get("PWD"))
        _assert_no_gcno(env, action)
        _assert_no_coverage_flags(env, action)
    _assert_instrumented_info(
        env,
        analysistest.target_under_test(env),
        expected_sources = ["kernel.cu", "kernel.cuh"],
        expected_metadata_paths = [],
    )
    return analysistest.end(env)

coverage_llvm_covmap_test = analysistest.make(
    _coverage_llvm_covmap_test_impl,
    config_settings = _COVERAGE_LLVM_COVMAP,
)

coverage_llvm_covmap_explicit_test = analysistest.make(
    _coverage_llvm_covmap_test_impl,
    config_settings = _COVERAGE_LLVM_COVMAP_EXPLICIT,
)

coverage_llvm_covmap_clang_test = analysistest.make(
    _coverage_llvm_covmap_test_impl,
    config_settings = _COVERAGE_LLVM_COVMAP_CLANG,
)

def _coverage_windows_msvc_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.true(env, len(actions) > 0, "no CudaCompile actions")
    for action in actions:
        asserts.equals(env, None, action.env.get("PWD"))
        _assert_no_gcno(env, action)
    _assert_instrumented_info(
        env,
        analysistest.target_under_test(env),
        expected_sources = ["kernel.cu", "kernel.cuh"],
        expected_metadata_paths = [],
    )
    return analysistest.end(env)

coverage_windows_msvc_test = analysistest.make(
    _coverage_windows_msvc_test_impl,
    config_settings = _COVERAGE,
)
