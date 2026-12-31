# map short component name to consumable targets
REGISTRY = {
    "cudart": ["cudart_all_files", "cudart_license", "cudart_headers", "cuda.h", "cuda", "cuda_runtime", "cuda_runtime_static", "cuda_runtime_auto", "cudadevrt_a", "cudadevrt_lib", "culibos_a"],  # device-runtime targets are not for end users.
    "nvcc": ["nvcc_all_files", "nvcc_license", "nvcc_headers", "compiler_root", "compiler_deps", "nvptxcompiler", "nvcc", "nvlink", "ptxas", "bin2c", "fatbinary", "link.stub", "cicc", "libdevice", "libdevice.10.bc"],
    "nvvm": ["nvvm_all_files", "nvvm_license", "nvvm_headers", "cicc", "libdevice", "libdevice.10.bc"],
    "cccl": ["cccl_all_files", "cccl_license", "cccl_headers", "libcudacxx", "cub", "thrust"],
    "crt": ["crt_all_files", "crt_license", "crt_headers", "crt"],
    "cuobjdump": ["cuobjdump_all_files", "cuobjdump_license", "cuobjdump_headers", "cuobjdump_bin"],
    "culibos": ["culibos_all_files", "culibos_license", "culibos_headers", "culibos_a"],  # culibos_a is not for end users.
    "cublas": ["cublas_all_files", "cublas_license", "cublas_headers", "cublas"],
    "cufft": ["cufft_all_files", "cufft_license", "cufft_headers", "cufft", "cufft_static"],
    "cufile": ["cufile", "cufile_all_files", "cufile_header_files", "cufile_headers", "cufile_license"],
    "cupti": ["cupti_all_files", "cupti_license", "cupti_headers", "cupti", "nvperf_host", "nvperf_target"],
    "curand": ["curand_all_files", "curand_license", "curand_headers", "curand"],
    "cusolver": ["cusolver_all_files", "cusolver_license", "cusolver_headers", "cusolver"],
    "cusparse": ["cusparse_all_files", "cusparse_license", "cusparse_headers", "cusparse"],
    "npp": ["npp_all_files", "npp_license", "npp_headers", "npp", "nppc", "nppi", "nppial", "nppicc", "nppidei", "nppif", "nppig", "nppim", "nppist", "nppisu", "nppitc", "npps"],
    "nsight_compute": ["nsight_compute_all_files", "nsight_compute_license", "nsight_compute_headers", "ncu_bin", "ncu_files"],
    "nsight_systems": ["nsight_systems_all_files", "nsight_systems_license", "nsight_systems_headers", "nsys_bin", "nsys_files"],
    "nvdisasm": ["nvdisasm_all_files", "nvdisasm_license", "nvdisasm_headers", "nvdisasm_bin"],
    "nvidia_fs": [],
    "nvjitlink": ["nvjitlink_all_files", "nvjitlink_license", "nvjitlink_headers", "nvjitlink", "nvjitlink_static"],
    "nvjpeg": ["nvjpeg_all_files", "nvjpeg_license", "nvjpeg_headers", "nvjpeg", "nvjpeg_static"],
    "nvml": ["nvml_all_files", "nvml_license", "nvml_headers", "nvml"],
    "nvprof": [],
    "profiler_api": ["profiler_api_all_files", "profiler_api_license", "profiler_api_headers", "profiler_api"],
    "sanitizer": ["sanitizer_all_files", "sanitizer_license", "sanitizer_headers", "compute_sanitizer_bin", "compute_sanitizer_files"],
    "nvrtc": ["nvrtc_all_files", "nvrtc_license", "nvrtc_headers", "nvrtc"],
    "nvtx": ["nvtx_all_files", "nvtx_license", "nvtx_headers", "nvtx", "nvtx3"],
}

# map short component name to full component name
FULL_COMPONENT_NAME = {
    "cudart": "cuda_cudart",
    "nvcc": "cuda_nvcc",
    "nvvm": "libnvvm",
    "cccl": "cuda_cccl",
    "crt": "cuda_crt",
    "culibos": "cuda_culibos",
    "cuobjdump": "cuda_cuobjdump",
    "cublas": "libcublas",
    "cufft": "libcufft",
    "cufile": "libcufile",
    "cupti": "cuda_cupti",
    "curand": "libcurand",
    "cusolver": "libcusolver",
    "cusparse": "libcusparse",
    "npp": "libnpp",
    "nsight_compute": "nsight_compute",
    "nsight_systems": "nsight_systems",
    "nvdisasm": "cuda_nvdisasm",
    "nvidia_fs": "nvidia_fs",
    "nvjitlink": "libnvjitlink",
    "nvjpeg": "libnvjpeg",
    "nvml": "cuda_nvml_dev",
    "profiler_api": "cuda_profiler_api",
    "sanitizer": "cuda_sanitizer_api",
    "nvrtc": "cuda_nvrtc",
    "nvtx": "cuda_nvtx",
}

# Optional command-line tools do not contribute compiler headers.
OPTIONAL_TOOL_COMPONENTS = ["cuobjdump", "nsight_compute", "nsight_systems", "nvdisasm"]
