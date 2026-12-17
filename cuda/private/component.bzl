"""The `cuda_component` repository rule.

This file loads only what the rule reads. Bazel keys the repository contents cache
by every .bzl file the rule's file loads, so a load from another repository would
re-fetch every component when that repository or Bazel changes.
"""

load("//cuda/private:template_helper.bzl", "template_helper")
load("//cuda/private:templates/registry.bzl", "REGISTRY")

def _patch_nvcc_profile_pre(repository_ctx, component_name):
    """nvcc after 13 needs to adjust nvcc.profile to support distributed components"""

    patch_nvcc_profile = False
    rename_files = {}

    if component_name != "nvcc":
        return patch_nvcc_profile, rename_files
    if getattr(repository_ctx.attr, "version") == None or repository_ctx.attr.version == "":
        fail("attribute `version` must be filled for 'nvcc' component")

    nvcc_major_version = int(repository_ctx.attr.version.split(".")[0])
    if nvcc_major_version >= 13:
        patch_nvcc_profile = True

    if patch_nvcc_profile:
        nvcc_profile = repository_ctx.attr.strip_prefix + "/bin/nvcc.profile"
        rename_files[nvcc_profile] = nvcc_profile + ".renamed_by_rules_cuda"

    return patch_nvcc_profile, rename_files

def _patch_nvcc_profile_post(repository_ctx, patch_nvcc_profile):
    if not patch_nvcc_profile:
        return

    nvcc_profile_content = repository_ctx.read("nvcc/bin/nvcc.profile.renamed_by_rules_cuda")
    lines = nvcc_profile_content.split("\n")
    for i, line in enumerate(lines):
        key_to_replace = ["CICC_PATH", "NVVMIR_LIBRARY_DIR"]
        for key in key_to_replace:
            s = line.find(key)
            if s == 0 or (s > 0 and line[s - 1] != "(" and line[s - 1] != "%"):  # ensure it is a env key assignment, not a reference
                # we will then pass the env from outside to
                new_line = key + " ?= " + key + "/in/nvcc.profile/replaced/by/rules_cuda/but/not/set/at/runtime"
                lines[i] = new_line
    nvcc_profile_content = "\n".join(lines)
    repository_ctx.file("nvcc/bin/nvcc.profile", nvcc_profile_content)

def component_is_reproducible(attr):
    """Whether a `cuda_component` with these attributes always fetches the same files.

    Args:
        attr: the attributes of the `cuda_component`.

    Returns:
        True if the archive is pinned by a checksum and the component has a version.
        Without a version, `defs.bzl` links to the one in `@cuda`.
    """
    pinned = attr.sha256 or attr.integrity
    versioned = attr.toolkit_version or attr.version
    return bool(pinned and versioned)

def _cuda_component_impl(repository_ctx):
    component_name = None
    if repository_ctx.attr.component_name:
        component_name = repository_ctx.attr.component_name
        if component_name not in REGISTRY:
            fail("invalid component '{}', available: {}".format(component_name, repr(REGISTRY.keys())))
    else:
        component_name = repository_ctx.name[len("cuda_"):]
        if component_name not in REGISTRY:
            fail("invalid derived component '{}', available: {}, ".format(component_name, repr(REGISTRY.keys())) +
                 " if derivation result is unexpected, please specify `component_name` attribute manually")

    if not repository_ctx.attr.url and not repository_ctx.attr.urls:
        fail("either attribute `url` or `urls` must be filled")
    if repository_ctx.attr.url and repository_ctx.attr.urls:
        fail("attributes `url` and `urls` cannot be used at the same time")

    patch_nvcc_profile, rename_files = _patch_nvcc_profile_pre(repository_ctx, component_name)

    repository_ctx.download_and_extract(
        url = repository_ctx.attr.url or repository_ctx.attr.urls,
        output = component_name,
        integrity = repository_ctx.attr.integrity,
        sha256 = repository_ctx.attr.sha256,
        stripPrefix = repository_ctx.attr.strip_prefix,
        rename_files = rename_files,
    )

    # Nsight Systems bundles a second copy of its installers after extraction.
    # They are not used by the installed tools or their runtime support files.
    if component_name == "nsight_systems":
        repository_ctx.delete("nsight_systems/.packages")

    _patch_nvcc_profile_post(repository_ctx, patch_nvcc_profile)

    toolkit_version = repository_ctx.attr.toolkit_version or repository_ctx.attr.version

    template_helper.generate_build(
        repository_ctx,
        libpath = "lib",
        components = {component_name: repository_ctx.name},
        is_cuda_repo = False,
        is_deliverable = True,
    )

    if toolkit_version:
        version_parts = toolkit_version.split(".")
        if len(version_parts) < 2:
            fail("toolkit_version must contain at least a major and minor version")
        template_helper.generate_defs_bzl(repository_ctx, version_parts[0], version_parts[1], False)
    else:
        # Manual components without version metadata inherit the toolkit's helpers.
        repository_ctx.symlink(Label("@cuda//:defs.bzl"), "defs.bzl")

    desc_name = repository_ctx.attr.descriptive_name or repository_ctx.attr.component_name
    repository_ctx.file(
        "{}/version.json".format(component_name),
        content = json.encode({
            component_name: {
                "name": desc_name,
                "version": repository_ctx.attr.version,
            },
        }),
    )

    # redistrib_<version>.json have fields of "license_path" which can be accessed
    # For example https://developer.download.nvidia.cn/compute/cuda/redist/redistrib_12.8.1.json
    #         "license_path": "cuda_cccl/LICENSE.txt"
    # can be accessed from https://developer.download.nvidia.cn/compute/cuda/redist/cuda_nvcc/LICENSE.txt
    license_path = repository_ctx.path("{}/LICENSE".format(component_name))
    if not license_path.exists:
        repository_ctx.file(
            license_path,
            content = (
                "Deliverable archive download from " + repr(repository_ctx.attr.url or repository_ctx.attr.urls) +
                " does not provides a LICENSE file.\n\nPlease consult deliverable archive provider for details."
            ),
        )

    # Bazel 8.3+ keeps reproducible repositories in the repository contents cache.
    if hasattr(repository_ctx, "repo_metadata"):
        return repository_ctx.repo_metadata(reproducible = component_is_reproducible(repository_ctx.attr))
    return None

cuda_component = repository_rule(
    implementation = _cuda_component_impl,
    attrs = {
        "component_name": attr.string(doc = "Short name of the component defined in registry."),
        "descriptive_name": attr.string(doc = "Official name of a component or simply the component name."),
        "integrity": attr.string(
            doc = "Expected checksum in Subresource Integrity format of the file downloaded. " +
                  "This must match the checksum of the file downloaded.",
        ),
        "sha256": attr.string(
            doc = "The expected SHA-256 of the file downloaded. This must match the SHA-256 of the file downloaded.",
        ),
        "strip_prefix": attr.string(
            doc = "A directory prefix to strip from the extracted files. " +
                  "Many archives contain a top-level directory that contains all of the useful files in archive.",
        ),
        "url": attr.string(
            doc = "A URL to a file that will be made available to Bazel. " +
                  "This must be a file, http or https URL." +
                  "Redirections are followed. Authentication is not supported. " +
                  "More flexibility can be achieved by the urls parameter that allows " +
                  "to specify alternative URLs to fetch from.",
        ),
        "urls": attr.string_list(
            doc = "A list of URLs to a file that will be made available to Bazel. " +
                  "Each entry must be a file, http or https URL. " +
                  "Redirections are followed. Authentication is not supported. " +
                  "URLs are tried in order until one succeeds, so you should list local mirrors first. " +
                  "If all downloads fail, the rule will fail.",
        ),
        "version": attr.string(doc = "A unique version number for component. Store in version.json file"),
        "toolkit_version": attr.string(
            doc = "CUDA Toolkit release containing this component. Used for version-gated BUILD evaluation.",
        ),
    },
)
