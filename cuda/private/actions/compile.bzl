load("@bazel_tools//tools/build_defs/cc:action_names.bzl", CC_ACTION_NAMES = "ACTION_NAMES")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("//cuda/private:action_names.bzl", "ACTION_NAMES")
load("//cuda/private:cuda_helper.bzl", "cuda_helper")
load("//cuda/private:rules/common.bzl", "ALLOW_CUDA_SRCS")

def make_compile_output(objects = [], gcno_files = []):
    """Construct the structured return value of `compile()`.

    Args:
        objects: A list of compiled object `File`s.
        gcno_files: A list of declared `.gcno` coverage note `File`s.

    Returns:
        A `struct` with `objects` and `gcno_files` fields.
    """
    return struct(
        objects = objects,
        gcno_files = gcno_files,
    )

def compile(
        ctx,
        cuda_toolchain,
        cc_toolchain,
        srcs,
        common,
        pic = False,
        rdc = False,
        _prefix = "_objs"):
    """Perform CUDA compilation, return compiled object and coverage metadata files.

    Notes:

    - If `rdc` is set to `True`, then an additional step of device link must be performed.
    - The rules should call this action only once in case srcs have non-unique basenames,
      say `foo/kernel.cu` and `bar/kernel.cu`.

    Args:
        ctx: A [context object](https://bazel.build/rules/lib/ctx).
        cuda_toolchain: A `platform_common.ToolchainInfo` of a cuda toolchain, Can be obtained with `find_cuda_toolchain(ctx)`.
        cc_toolchain: A `CcToolchainInfo`. Can be obtained with `find_cpp_toolchain(ctx)`.
        srcs: A list of `File`s to be compiled.
        common: A cuda common object. Can be obtained with `cuda_helper.create_common(ctx)`
        pic: Whether the `srcs` are compiled for position independent code.
        rdc: Whether the `srcs` are compiled for relocatable device code.
        _prefix: DON'T USE IT! Prefix of the output dir. Exposed for device link to redirect the output.

    Returns:
        A `struct` with fields:
            - `objects`: A list of compiled object `File`s.
            - `gcno_files`: A list of declared `.gcno` coverage note `File`s.
    """
    actions = ctx.actions
    host_compiler = cc_common.get_tool_for_action(feature_configuration = common.cc_feature_config, action_name = CC_ACTION_NAMES.cpp_compile)
    cuda_compiler = cuda_toolchain.compiler_executable

    artifact_category_name = cuda_helper.get_artifact_category_from_action(ACTION_NAMES.cuda_compile, pic, rdc)

    basename_counter = {}
    src_and_indexed_basenames = []
    for src in srcs:
        # this also filter out all header files
        basename = cuda_helper.get_basename_without_ext(src.basename, ALLOW_CUDA_SRCS, fail_if_not_match = False)
        if not basename:
            continue
        basename_index = basename_counter.setdefault(basename, default = 0)
        basename_counter[basename] += 1
        src_and_indexed_basenames.append((src, basename, basename_index))

    emit_coverage = cuda_helper.is_enabled(common.cuda_feature_config, "gcc_coverage_map_format")
    coverage_artifact_category_name = (
        cuda_helper.get_coverage_artifact_category_from_action(ACTION_NAMES.cuda_compile, pic, rdc) if emit_coverage else None
    )

    objects = []
    gcno_files = []
    for src, basename, basename_index in src_and_indexed_basenames:
        filename = cuda_helper.get_artifact_name(cuda_toolchain, artifact_category_name, basename)

        # Objects are placed in <_prefix>/<tgt_name>/<filename>.
        # For files with the same basename, say srcs = ["kernel.cu", "foo/kernel.cu", "bar/kernel.cu"], we get
        # <_prefix>/<tgt_name>/0/kernel.<ext>, <_prefix>/<tgt_name>/1/kernel.<ext>, <_prefix>/<tgt_name>/2/kernel.<ext>.
        # Otherwise, the index is not presented.
        if basename_counter[basename] > 1:
            filename = "{}/{}".format(basename_index, filename)
        obj_file = actions.declare_file("{}/{}/{}".format(_prefix, ctx.attr.name, filename))
        objects.append(obj_file)

        outputs = [obj_file]
        gcno_file = None
        if emit_coverage:
            # Both GCC and Clang (whether invoked directly or as nvcc's host compiler via -o <obj_file>)
            # write the gcov notes file next to the output object file with its extension replaced by .gcno.
            gcno_filename = cuda_helper.get_artifact_name(cuda_toolchain, coverage_artifact_category_name, basename)
            gcno_file = actions.declare_file(gcno_filename, sibling = obj_file)
            outputs.append(gcno_file)
            gcno_files.append(gcno_file)

        var = cuda_helper.create_compile_variables(
            cuda_toolchain,
            common.cuda_feature_config,
            common.cuda_archs_info,
            common.sysroot,
            source_file = src.path,
            output_file = obj_file.path,
            host_compiler = host_compiler,
            compile_flags = common.compile_flags,
            host_compile_flags = common.host_compile_flags,
            toolchain_host_compile_flags = common.toolchain_host_compile_flags,
            include_paths = common.includes,
            quote_include_paths = common.quote_includes,
            system_include_paths = common.system_includes,
            external_include_paths = common.external_includes,
            defines = common.local_defines + common.defines,
            host_defines = common.host_local_defines + common.host_defines,
            ptxas_flags = common.ptxas_flags,
            cpp_copts = common.cpp_copts,
            cpp_cxxopts = common.cpp_cxxopts,
            cpp_linkopts = common.cpp_linkopts,
            gcov_gcno_file = gcno_file.path if gcno_file else None,
            use_pic = pic,
            use_rdc = rdc,
        )
        cmd = cuda_helper.get_command_line(common.cuda_feature_config, ACTION_NAMES.cuda_compile, var)
        env = cuda_helper.get_environment_variables(common.cuda_feature_config, ACTION_NAMES.cuda_compile, var)

        args = actions.args()
        args.add_all(cmd)

        actions.run(
            executable = cuda_compiler,
            arguments = [args],
            outputs = outputs,
            inputs = depset([src], transitive = [common.headers, cc_toolchain.all_files, cuda_toolchain.all_files]),
            env = env,
            mnemonic = "CudaCompile",
            progress_message = "Compiling %s" % src.path,
        )
    return make_compile_output(
        objects = objects,
        gcno_files = gcno_files,
    )
