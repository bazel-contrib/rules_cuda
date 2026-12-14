#include "host.cuh"

__global__ void unused_kernel(int* out) { *out = 1; }

int host_sign(int x) {
  if (x < 0) {
    return -1;  // not reached by host_coverage_test
  }
  return 1;  // reached by host_coverage_test
}
