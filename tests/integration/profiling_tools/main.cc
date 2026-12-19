#include <cstdio>
#include <cstring>
#include <sys/utsname.h>
#include "kernel.h"

int main(int argc, char ** argv) {
  utsname host{};
  if (uname(&host) != 0) return 2;
#ifdef __aarch64__
  const char * compiled = "aarch64";
#else
  const char * compiled = "x86_64";
#endif
  std::printf("VALIDATION_HOST %s COMPILED %s\n", host.machine, compiled);
  if (std::strcmp(host.machine, compiled) != 0) return 3;
  const int result = validate_gpu();
  if (result) return result;
  if (argc > 1 && std::strcmp(argv[1], "--fail") == 0) return 23;
  std::puts("VALIDATION_PASS");
  return 0;
}
