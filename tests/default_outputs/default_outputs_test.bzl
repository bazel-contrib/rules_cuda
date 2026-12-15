"""Analysis tests for the default outputs of cuda_library and cuda_objects."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")
load("//cuda/private:providers.bzl", "CudaInfo")

_DepObjectsInfo = provider(
    doc = "The default outputs of the cuda_objects deps of the target under test.",
    fields = {"paths": "list of file paths"},
)

def _dep_objects_aspect_impl(_target, ctx):
    paths = []
    for dep in getattr(ctx.rule.attr, "deps", []):
        if CudaInfo in dep and dep[CudaInfo].rdc_objects.to_list():
            paths.extend([f.path for f in dep[DefaultInfo].files.to_list()])
    return [_DepObjectsInfo(paths = paths)]

_dep_objects_aspect = aspect(implementation = _dep_objects_aspect_impl)

def _default_outputs_test_impl(ctx):
    env = analysistest.begin(ctx)
    target = analysistest.target_under_test(env)

    producers = {}
    for action in analysistest.target_actions(env):
        for output in action.outputs.to_list():
            producers[output.path] = action

    # Walk back from the default outputs through the actions of the target under test.
    pending = [f.path for f in target[DefaultInfo].files.to_list()]
    visited = {}
    read = {}
    compiles = 0
    for _ in range(len(producers)):
        if not pending:
            break
        next_pending = []
        for path in pending:
            action = producers.get(path)
            if action == None:
                continue
            key = action.outputs.to_list()[0].path
            if key in visited:
                continue
            visited[key] = True
            if action.mnemonic == "CudaCompile":
                compiles += 1
                continue
            for f in action.inputs.to_list():
                read[f.path] = True
                next_pending.append(f.path)
        pending = next_pending

    asserts.equals(env, 1, compiles, "CudaCompile actions the default outputs of a one-source target need")
    for path in target[_DepObjectsInfo].paths:
        asserts.true(env, path in read, "default output {} of a cuda_objects dep is not linked".format(path))
    return analysistest.end(env)

default_outputs_test = analysistest.make(
    _default_outputs_test_impl,
    extra_target_under_test_aspects = [_dep_objects_aspect],
)

default_outputs_opt_test = analysistest.make(
    _default_outputs_test_impl,
    config_settings = {"//command_line_option:compilation_mode": "opt"},
    extra_target_under_test_aspects = [_dep_objects_aspect],
)
