#!/usr/bin/env bash
# Run only after native verification has been authorized for the supplied SHA.
set -euo pipefail

expected_sha=${1:?supply the approved candidate commit}
test "$(git rev-parse HEAD)" = "$expected_sha"
test -z "$(git status --porcelain --untracked-files=normal)"

targets=(
  test/unit/math/prim/functor/dde_retard_integrator_test
  test/unit/math/rev/functor/dde_retard_integrator_rev_test
  test/unit/math/prim/functor/dde_rk45_test
  test/unit/math/rev/functor/dde_rk45_rev_test
  test/unit/math/rev/functor/dde_jacobian_rev_test
)

# Fresh objects for these targets; make builds their declared TBB dependencies.
# No broad clean, whole-library test suite or network dependency update.
for target in "${targets[@]}"; do
  rm -f -- "$target" "$target.o" "$target.d"
done
make -j"${KB_COMPUTE_CPUS:-1}" O=1 "${targets[@]}"
for target in "${targets[@]}"; do
  "$target"
done
printf 'DDE_HISTORY_ACCEPTANCE_OK commit=%s files=%s\n' "$expected_sha" "${#targets[@]}"
