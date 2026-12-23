load("@bazel_tools//tools/cpp:toolchain_utils.bzl", "find_cpp_toolchain", "use_cpp_toolchain")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("//cuda/private:actions/compile.bzl", "compile")
load("//cuda/private:cuda_helper.bzl", "cuda_helper")
load("//cuda/private:providers.bzl", "CudaCoverageInfo", "CudaInfo")
load("//cuda/private:rules/common.bzl", "ALLOW_CUDA_HDRS", "ALLOW_CUDA_SRCS")
load("//cuda/private:toolchain.bzl", "find_cuda_toolchain", "use_cuda_toolchain")

def _use_pic_for_binaries(ctx, cc_toolchain, cc_feature_config):
    """Returns whether executables link PIC objects, as rules_cc decides it when it archives a cuda_library.

    `--force_pic` is not readable from Starlark; under it in opt mode this returns False for toolchains without
    prefer_pic_for_opt_binaries, which only makes the default output the rdc variant no executable links.
    """
    if not cc_toolchain.needs_pic_for_dynamic_libraries(feature_configuration = cc_feature_config):
        return False
    return ctx.var["COMPILATION_MODE"] != "opt" or cc_common.is_enabled(
        feature_configuration = cc_feature_config,
        feature_name = "prefer_pic_for_opt_binaries",
    )

def _cuda_objects_impl(ctx):
    attr = ctx.attr
    cuda_helper.check_srcs_extensions(ctx, ALLOW_CUDA_SRCS + ALLOW_CUDA_HDRS, "cuda_object")

    cc_toolchain = find_cpp_toolchain(ctx)
    cuda_toolchain = find_cuda_toolchain(ctx)

    common = cuda_helper.create_common(ctx)

    # flatten first, so that non-unique basenames can be properly deduplicated
    src_files = []
    for src in ctx.attr.srcs:
        src_files.extend(src[DefaultInfo].files.to_list())

    # merge deps' direct objects and archive objects as our archive objects
    archive_objects = depset(transitive = [dep[CudaInfo].objects for dep in attr.deps if CudaInfo in dep] +
                                          [dep[CudaInfo].archive_objects for dep in attr.deps if CudaInfo in dep])
    archive_pic_objects = depset(transitive = [dep[CudaInfo].pic_objects for dep in attr.deps if CudaInfo in dep] +
                                              [dep[CudaInfo].archive_pic_objects for dep in attr.deps if CudaInfo in dep])
    archive_rdc_objects = depset(transitive = [dep[CudaInfo].rdc_objects for dep in attr.deps if CudaInfo in dep] +
                                              [dep[CudaInfo].archive_rdc_objects for dep in attr.deps if CudaInfo in dep])
    archive_rdc_pic_objects = depset(transitive = [dep[CudaInfo].rdc_pic_objects for dep in attr.deps if CudaInfo in dep] +
                                                  [dep[CudaInfo].archive_rdc_pic_objects for dep in attr.deps if CudaInfo in dep])

    # direct outputs
    compile_outputs = compile(ctx, cuda_toolchain, cc_toolchain, src_files, common, pic = False, rdc = False)
    pic_compile_outputs = compile(ctx, cuda_toolchain, cc_toolchain, src_files, common, pic = True, rdc = False)
    rdc_compile_outputs = compile(ctx, cuda_toolchain, cc_toolchain, src_files, common, pic = False, rdc = True)
    rdc_pic_compile_outputs = compile(ctx, cuda_toolchain, cc_toolchain, src_files, common, pic = True, rdc = True)
    objects = depset(compile_outputs.objects)
    pic_objects = depset(pic_compile_outputs.objects)
    rdc_objects = depset(rdc_compile_outputs.objects)
    rdc_pic_objects = depset(rdc_pic_compile_outputs.objects)
    use_pic = _use_pic_for_binaries(ctx, cc_toolchain, common.cc_feature_config)

    coverage_deps = [dep[CudaCoverageInfo] for dep in attr.deps if CudaCoverageInfo in dep]
    gcno_depset = depset(direct = compile_outputs.gcno_files, transitive = [c.gcno_files for c in coverage_deps])
    pic_gcno_depset = depset(direct = pic_compile_outputs.gcno_files, transitive = [c.pic_gcno_files for c in coverage_deps])
    rdc_gcno_depset = depset(direct = rdc_compile_outputs.gcno_files, transitive = [c.rdc_gcno_files for c in coverage_deps])
    rdc_pic_gcno_depset = depset(direct = rdc_pic_compile_outputs.gcno_files, transitive = [c.rdc_pic_gcno_files for c in coverage_deps])

    compilation_ctx = cc_common.create_compilation_context(
        headers = common.headers,
        includes = depset(common.includes),
        system_includes = depset(common.system_includes),
        quote_includes = depset(common.quote_includes),
        defines = depset(common.host_defines),
        local_defines = depset(common.host_local_defines),
    )

    cc_info = cc_common.merge_cc_infos(
        direct_cc_infos = [CcInfo(compilation_context = compilation_ctx)],
        cc_infos = [common.transitive_cc_info],
    )

    return [
        # default output is only enabled for the rdc objects a consuming cuda_library archives for executables,
        # otherwise, when you build with
        #
        # > bazel build //cuda_objects/that/needs/rdc/...
        #
        # compiling errors might be trigger due to objects and pic_objects been built if srcs require device link,
        # and the other rdc variant would run nvcc a second time for objects no executable links.
        DefaultInfo(files = rdc_pic_objects if use_pic else rdc_objects),
        OutputGroupInfo(
            objects = objects,
            pic_objects = pic_objects,
            rdc_objects = rdc_objects,
            rdc_pic_objects = rdc_pic_objects,
        ),
        CcInfo(
            compilation_context = cc_info.compilation_context,
            linking_context = cc_info.linking_context,
        ),
        cuda_helper.create_cuda_info(
            defines = depset(common.defines),
            objects = objects,
            pic_objects = pic_objects,
            rdc_objects = rdc_objects,
            rdc_pic_objects = rdc_pic_objects,
            archive_objects = archive_objects,
            archive_pic_objects = archive_pic_objects,
            archive_rdc_objects = archive_rdc_objects,
            archive_rdc_pic_objects = archive_rdc_pic_objects,
        ),
        CudaCoverageInfo(
            gcno_files = gcno_depset,
            pic_gcno_files = pic_gcno_depset,
            rdc_gcno_files = rdc_gcno_depset,
            rdc_pic_gcno_files = rdc_pic_gcno_depset,
        ),
        coverage_common.instrumented_files_info(
            ctx,
            source_attributes = ["srcs", "hdrs"],
            dependency_attributes = ["deps"],
        ),
    ]

cuda_objects = rule(
    doc = """This rule produces incomplete object files that can only be consumed by `cuda_library`. It is created for relocatable device
code and device link time optimization source files.""",
    implementation = _cuda_objects_impl,
    attrs = {
        "srcs": attr.label_list(allow_files = ALLOW_CUDA_SRCS + ALLOW_CUDA_HDRS),
        "hdrs": attr.label_list(allow_files = ALLOW_CUDA_HDRS),
        "deps": attr.label_list(providers = [[CcInfo], [CudaInfo]]),
        "includes": attr.string_list(doc = "List of include dirs to be added to the compile line."),
        # host_* attrs will be passed transitively to cc_* and cuda_* targets
        "host_copts": attr.string_list(doc = "Add these options to the CUDA host compilation command."),
        "host_defines": attr.string_list(doc = "List of defines to add to the compile line."),
        "host_local_defines": attr.string_list(doc = "List of defines to add to the compile line, but only apply to this rule."),
        # non-host attrs will be passed transitively to cuda_* targets only.
        "copts": attr.string_list(doc = "Add these options to the CUDA device compilation command."),
        "defines": attr.string_list(doc = "List of defines to add to the compile line."),
        "local_defines": attr.string_list(doc = "List of defines to add to the compile line, but only apply to this rule."),
        "ptxasopts": attr.string_list(doc = "Add these flags to the ptxas command."),
        "archs": attr.string_list(doc = "Cuda arch specs for this target only. If specified, cuda archs passed from commandline will be ignored"),
        "_cc_toolchain": attr.label(default = "@bazel_tools//tools/cpp:current_cc_toolchain"),  # legacy behaviour
        "_default_cuda_copts": attr.label(default = "//cuda:copts"),
        "_default_host_copts": attr.label(default = "//cuda:host_copts"),
        "_cc_host_compile_flags_to_skip": attr.label(default = "//cuda:cc_host_compile_flags_to_skip"),
        "_default_cuda_archs": attr.label(default = "//cuda:archs"),
    },
    fragments = ["cpp"],
    toolchains = use_cpp_toolchain() + use_cuda_toolchain(),
    provides = [DefaultInfo, OutputGroupInfo, CcInfo, CudaInfo, InstrumentedFilesInfo],
)
