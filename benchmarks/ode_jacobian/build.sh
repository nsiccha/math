#!/usr/bin/env bash
# Build the ODE Jacobian benchmark against this Stan Math checkout.
# Uses the checkout's compiler and dependency configuration in make/local.
# Extra arguments are passed to make, e.g. ./build.sh -j2 O=1.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec "${MAKE:-make}" -C "$here" "$@"
