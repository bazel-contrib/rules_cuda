load("@bazel_skylib//lib:unittest.bzl", "asserts", "unittest")
load("//cuda/private:repositories.bzl", "component_is_reproducible")

def _attr(**kwargs):
    attrs = {"integrity": "", "sha256": "", "toolkit_version": "", "version": ""}
    return struct(**(attrs | kwargs))

def _component_is_reproducible_test_impl(ctx):
    env = unittest.begin(ctx)

    asserts.true(env, component_is_reproducible(_attr(sha256 = "00", toolkit_version = "12.6")))
    asserts.true(env, component_is_reproducible(_attr(integrity = "sha256-AA==", version = "12.6.85")))

    # The download is not pinned.
    asserts.false(env, component_is_reproducible(_attr(toolkit_version = "12.6")))

    # Without a version, defs.bzl links to the one in @cuda.
    asserts.false(env, component_is_reproducible(_attr(sha256 = "00")))

    return unittest.end(env)

_component_is_reproducible_test = unittest.make(_component_is_reproducible_test_impl)

def component_is_reproducible_test(name):
    unittest.suite(name, _component_is_reproducible_test)
