"""Tests for cc_import_dll."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("//cuda/private:os_helpers.bzl", "cc_import_dll")

def _cc_import_dll_test_impl(ctx):
    env = analysistest.begin(ctx)

    interface_libraries = []
    dynamic_libraries = []
    linking_context = analysistest.target_under_test(env)[CcInfo].linking_context
    for linker_input in linking_context.linker_inputs.to_list():
        for library in linker_input.libraries:
            if library.interface_library:
                interface_libraries.append(library.interface_library.basename)
            if library.dynamic_library:
                dynamic_libraries.append(library.dynamic_library.basename)

    asserts.equals(env, ctx.attr.expected_interface_libraries, interface_libraries)
    asserts.equals(env, ctx.attr.expected_dynamic_libraries, dynamic_libraries)

    return analysistest.end(env)

cc_import_dll_test = analysistest.make(
    _cc_import_dll_test_impl,
    attrs = {
        "expected_dynamic_libraries": attr.string_list(),
        "expected_interface_libraries": attr.string_list(),
    },
)

def _make_test(name, interface_library, shared_library, expected_dynamic_libraries):
    import_name = name + "_import"
    cc_import_dll(
        name = import_name,
        interface_library = interface_library,
        shared_library = shared_library,
    )
    cc_import_dll_test(
        name = name + "_test",
        expected_dynamic_libraries = expected_dynamic_libraries,
        expected_interface_libraries = [interface_library] if interface_library else [],
        target_under_test = import_name,
    )

def cc_import_dll_tests():
    """Test that the DLL is imported if there is one."""

    _make_test(
        name = "with_dll",
        interface_library = "foo.lib",
        shared_library = [
            "bin/foo64_*.dll",
            "foo64_*.dll",
        ],
        expected_dynamic_libraries = ["foo64_1.dll"],
    )

    # The system provides the DLL.
    _make_test(
        name = "without_dll",
        interface_library = "no_dll.lib",
        shared_library = ["no_dll64_*.dll"],
        expected_dynamic_libraries = [],
    )

    # Another DLL loads the DLL.
    _make_test(
        name = "only_dll",
        interface_library = None,
        shared_library = ["foo64_*.dll"],
        expected_dynamic_libraries = ["foo64_1.dll"],
    )

    _make_test(
        name = "nothing",
        interface_library = None,
        shared_library = ["no_dll64_*.dll"],
        expected_dynamic_libraries = [],
    )
