#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "kernel.h"

extern "C" __global__ void rules_cuda_profile_kernel(const int * input, int * output, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) output[i] = input[i] * 3 + 7;
}

int validate_gpu() {
  cudaDeviceProp properties{};
  cudaError_t status = cudaGetDeviceProperties(&properties, 0);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA_SETUP_ERROR %s\n", cudaGetErrorString(status));
    return 4;
  }
  std::printf("VALIDATION_GPU %s SM %d%d\n", properties.name, properties.major, properties.minor);
  constexpr int count = 257;
  for (int lifetime = 0; lifetime < 2; ++lifetime) {
    std::vector<int> input(count), output(count + 2, -99);
    for (int i = 0; i < count; ++i) input[i] = i + lifetime * 1009;
    int * device_input = nullptr;
    int * device_output = nullptr;
    const auto check = [](cudaError_t error) {
      if (error != cudaSuccess) std::fprintf(stderr, "CUDA_ERROR %s\n", cudaGetErrorString(error));
      return error == cudaSuccess;
    };
    if (!check(cudaMalloc(&device_input, count * sizeof(int)))) return 5;
    if (!check(cudaMalloc(&device_output, (count + 2) * sizeof(int)))) {
      cudaFree(device_input);
      return 5;
    }
    bool ok = check(cudaMemcpy(device_input, input.data(), count * sizeof(int), cudaMemcpyHostToDevice)) &&
      check(cudaMemcpy(device_output, output.data(), (count + 2) * sizeof(int), cudaMemcpyHostToDevice));
    if (ok) {
      rules_cuda_profile_kernel<<<3, 128>>>(device_input, device_output + 1, count);
      ok = check(cudaGetLastError()) && check(cudaDeviceSynchronize()) &&
        check(cudaMemcpy(output.data(), device_output, (count + 2) * sizeof(int), cudaMemcpyDeviceToHost));
    }
    const bool freed_output = check(cudaFree(device_output));
    const bool freed_input = check(cudaFree(device_input));
    if (!ok || !freed_output || !freed_input) return 6;
    if (output.front() != -99 || output.back() != -99) return 7;
    for (int i = 0; i < count; ++i) if (output[i + 1] != input[i] * 3 + 7) return 8;
  }
  return 0;
}
