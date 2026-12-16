#!/usr/bin/env bash

# The runfiles library may export the launcher's own tree while initializing.
declare -A incoming_runfiles=()
for name in RUNFILES_DIR RUNFILES_MANIFEST_FILE RUNFILES_MANIFEST_ONLY; do
  if [[ -v "$name" ]]; then
    incoming_runfiles["$name"]="${!name}"
  fi
done

# --- begin runfiles.bash initialization v3 ---
# Copy-pasted from the Bazel Bash runfiles library v3.
set -uo pipefail; set +e; f=bazel_tools/tools/bash/runfiles/runfiles.bash
# shellcheck disable=SC1090
source "${RUNFILES_DIR:-/dev/null}/$f" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "${RUNFILES_MANIFEST_FILE:-/dev/null}" | cut -f2- -d' ')" 2>/dev/null || \
  source "$0.runfiles/$f" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "$0.runfiles_manifest" | cut -f2- -d' ')" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "$0.exe.runfiles_manifest" | cut -f2- -d' ')" 2>/dev/null || \
  { echo>&2 "ERROR: cannot find $f"; exit 1; }; f=; set -e
# --- end runfiles.bash initialization v3 ---

%{path_setup}

tool="$(rlocation '%{tool}')"
# Keep the application's incoming context, including explicitly empty values.
for name in RUNFILES_DIR RUNFILES_MANIFEST_FILE RUNFILES_MANIFEST_ONLY; do
  if [[ "${incoming_runfiles[$name]+present}" ]]; then
    export "$name=${incoming_runfiles[$name]}"
  else
    unset "$name"
  fi
done
if %{sudo}; then
  # Resolve the tool before elevation. Request the test/runfiles environment
  # without overriding sudo's filtering of loader variables.
  sudo_args=(-E)
  if [[ -n "${TEST_SRCDIR:-}" ]]; then
    sudo_args+=(-n)
  fi
  exec sudo "${sudo_args[@]}" -- "$tool" %{default_args} "$@"
fi
exec "$tool" %{default_args} "$@"
