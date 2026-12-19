#!/usr/bin/env bash
# This shim never elevates privileges or invokes the system sudo.
set -euo pipefail
printf '%s\0' "$@" > "$TEST_TMPDIR/sudo_args"
if [[ "${FAKE_SUDO_EXIT_CODE:-0}" != 0 ]]; then
  exit "$FAKE_SUDO_EXIT_CODE"
fi
test "$1" = -E
shift
if [[ "${EXPECT_NONINTERACTIVE:-1}" = 1 ]]; then
  test "$1" = -n
  shift
fi
test "$1" = --
shift
# Model loader-variable filtering: the wrapper must not re-inject these.
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH
exec "$@"
