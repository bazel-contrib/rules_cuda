"""Analysis tests for coverage support in cuda_library and cuda_objects."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")

# Fixed compilation mode: the expected notes depend on it, and `-c opt` on the command line would otherwise carry over.
_COVERAGE = {
    "//command_line_option:collect_code_coverage": True,
    "//command_line_option:compilation_mode": "fastbuild",
    "//command_line_option:instrumentation_filter": "/tests/coverage[/:]",
}

_COVERAGE_OPT = dict(_COVERAGE, **{"//command_line_option:compilation_mode": "opt"})

_COVERAGE_FILTERED_OUT = dict(_COVERAGE, **{"//command_line_option:instrumentation_filter": "-/tests/coverage[/:]"})

# Host compiler flags that make gcc write a .gcno: `--coverage` from the toolchain's own `coverage` feature (rules_cc's
# autoconfigured toolchain), or `-ftest-coverage` from the legacy `gcc_coverage_map_format` feature.
_HOST_GCOV_FLAGS = [["-Xcompiler", "--coverage"], ["-Xcompiler", "-ftest-coverage"]]

def _compile_actions(env):
    return [a for a in analysistest.target_actions(env) if a.mnemonic == "CudaCompile"]

def _object(action):
    return [f for f in action.outputs.to_list() if f.extension == "o"][0]

def _gcno_outputs(action):
    return [f for f in action.outputs.to_list() if f.extension == "gcno"]

def _contains(argv, flags):
    for i in range(len(argv) - len(flags) + 1):
        if argv[i:i + len(flags)] == flags:
            return True
    return False

def _assert_instrumented(env, action):
    asserts.true(
        env,
        any([_contains(action.argv, flags) for flags in _HOST_GCOV_FLAGS]),
        "host gcov flags missing from {}".format(action.argv),
    )

    # The .gcda path gcc records must not name the sandbox.
    asserts.equals(env, "/proc/self/cwd", action.env.get("PWD"))

    # gcc writes the notes file next to the `-o` object, so it must be a declared output there.
    obj = _object(action)
    asserts.equals(
        env,
        [obj.dirname + "/" + obj.basename[:-len(".o")] + ".gcno"],
        [f.path for f in _gcno_outputs(action)],
    )

def _assert_not_instrumented(env, action):
    asserts.false(env, "-fprofile-arcs" in action.argv, "unexpected gcov flags in {}".format(action.argv))
    asserts.equals(env, [], _gcno_outputs(action))

def _assert_instrumented_files(env, gcno_actions):
    info = analysistest.target_under_test(env)[InstrumentedFilesInfo]
    asserts.equals(
        env,
        sorted(["kernel.cu", "kernel.cuh"]),
        sorted([f.basename for f in info.instrumented_files.to_list()]),
    )
    expected = [f.path for a in gcno_actions for f in _gcno_outputs(a)]
    asserts.true(env, len(expected) > 0, "no .gcno files expected in the metadata")
    asserts.equals(env, sorted(expected), sorted([f.path for f in info.metadata_files.to_list()]))

def _is_pic(action):
    return _object(action).basename.endswith(".pic.o")

def _is_rdc(action):
    return "-rdc=true" in action.argv

def _coverage_library_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.true(env, len(actions) > 0, "no CudaCompile actions")
    for action in actions:
        _assert_instrumented(env, action)

    # fastbuild links pic objects only, so only their notes files are coverage metadata.
    _assert_instrumented_files(env, [a for a in actions if _is_pic(a)])
    return analysistest.end(env)

coverage_library_test = analysistest.make(
    _coverage_library_test_impl,
    config_settings = _COVERAGE,
)

def _coverage_library_opt_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.true(env, len(actions) > 0, "no CudaCompile actions")
    for action in actions:
        _assert_instrumented(env, action)

    # opt links non-pic objects into binaries and pic objects into shared libraries, like cc_library.
    _assert_instrumented_files(env, actions)
    return analysistest.end(env)

coverage_library_opt_test = analysistest.make(
    _coverage_library_opt_test_impl,
    config_settings = _COVERAGE_OPT,
)

def _coverage_objects_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.true(env, len([a for a in actions if _is_rdc(a)]) > 0, "no rdc CudaCompile actions")
    asserts.true(env, len([a for a in actions if not _is_rdc(a)]) > 0, "no non-rdc CudaCompile actions")
    for action in actions:
        _assert_instrumented(env, action)

    # The notes are metadata of the `cuda_library` that archives the objects, not of this target, so coverage does not
    # force compiles no link uses.
    info = analysistest.target_under_test(env)[InstrumentedFilesInfo]
    asserts.equals(
        env,
        sorted(["kernel.cu", "kernel.cuh"]),
        sorted([f.basename for f in info.instrumented_files.to_list()]),
    )
    asserts.equals(env, [], info.metadata_files.to_list())
    return analysistest.end(env)

coverage_objects_test = analysistest.make(
    _coverage_objects_test_impl,
    config_settings = _COVERAGE,
)

def _assert_objects_notes(env, target, basenames):
    # The library has no sources of its own: these notes come from the `cuda_objects` it archives. Executed counts are
    # written under the stem of the object that is linked, so the notes must be exactly those of the variants this
    # library links, and no others (those would force compiles no link uses).
    info = analysistest.target_under_test(env)[InstrumentedFilesInfo]
    asserts.equals(
        env,
        sorted(["tests/coverage/_objs/{}/{}".format(target, name) for name in basenames]),
        sorted([f.short_path for f in info.metadata_files.to_list()]),
    )

def _coverage_library_with_objects_test_impl(ctx):
    env = analysistest.begin(ctx)

    # The library archives the non-rdc pic objects of :objs, and no rdc ones.
    _assert_objects_notes(env, "objs", ["kernel.pic.gcno"])
    return analysistest.end(env)

coverage_library_with_objects_test = analysistest.make(
    _coverage_library_with_objects_test_impl,
    config_settings = _COVERAGE,
)

def _coverage_rdc_library_with_objects_opt_test_impl(ctx):
    env = analysistest.begin(ctx)

    # :objs_prefer_pic reports only its pic notes under opt, but the library, without that feature, links non-pic too.
    _assert_objects_notes(env, "objs_prefer_pic", ["kernel.rdc.gcno", "kernel.rdc.pic.gcno"])
    return analysistest.end(env)

coverage_rdc_library_with_objects_opt_test = analysistest.make(
    _coverage_rdc_library_with_objects_opt_test_impl,
    config_settings = _COVERAGE_OPT,
)

def _not_instrumented_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = _compile_actions(env)
    asserts.true(env, len(actions) > 0, "no CudaCompile actions")
    for action in actions:
        _assert_not_instrumented(env, action)
    info = analysistest.target_under_test(env)[InstrumentedFilesInfo]
    asserts.equals(env, [], info.metadata_files.to_list())
    return analysistest.end(env)

coverage_disabled_test = analysistest.make(_not_instrumented_test_impl)

coverage_filtered_out_test = analysistest.make(
    _not_instrumented_test_impl,
    config_settings = _COVERAGE_FILTERED_OUT,
)
