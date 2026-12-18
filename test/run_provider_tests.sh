#!/bin/bash
# Runs the tests for one external library ("provider") against a Mosaic build.
#
#   test/run_provider_tests.sh <provider> [build-dir] [extra ctest args...]
#
# Providers: blas (the general suite, with OpenBLAS for the CBLAS interface
# tests), tblis, gsl, mkl, cuda. build-dir defaults to ./build.
#
# Source the provider's environment first, so generated kernels compile
# against that library:
#   source "$PATH_TO_MOSAIC_ARTIFACT/scripts/mosaic_env_var.sh" <provider>
# Mosaic reads INCLUDE_PATH, LIB_PATH, DYNAMIC_LIB_FILES and INCLUDE_HEADERS
# for every kernel it compiles, and OpenBLAS, GSL's gslcblas and MKL all
# define the same cblas_* symbols, so run each provider in its own
# environment and ctest invocation rather than all tests at once.
set -euo pipefail

provider="${1:?usage: $0 <blas|tblis|gsl|mkl|cuda> [build-dir] [ctest args...]}"
build="${2:-build}"
shift $(( $# >= 2 ? 2 : 1 ))

# Interface tests that need a library, by provider.
TBLIS='^interface\.([A-Za-z]*[Tt]blis[A-Za-z]*|DimReduceDot|tensorPlusSampleCode)$'
GSL='^interface\.[A-Za-z]*(GSL|[Gg]sl)[A-Za-z]*$'
MKL='^interface\.[A-Za-z]*(MKL|[Mm]kl)[A-Za-z]*$'
CUDA='^interface\.[A-Za-z]*[Cc]uda[A-Za-z]*$'
# Needs Stardust data that is not set up anywhere yet.
STARDUST='^interface\.[A-Za-z]*[Ss]tardust[A-Za-z]*$'
# taco-cli-test: debug "temp dir" output breaks the expected CLI output.
KNOWN_FAILURES='^taco-cli-test$'
# Written to the working directory (SMTpython.py), so run one at a time.
SERIAL='^accelerateNotation\.'

if [ -z "${DYNAMIC_LIB_FILES+x}" ]; then
  echo "DYNAMIC_LIB_FILES is not set: source mosaic_env_var.sh $provider first" >&2
  exit 2
fi

jobs="${CTEST_JOBS:-$(nproc)}"
run() { ctest --test-dir "$build" --output-on-failure --timeout 600 "$@"; }

case "$provider" in
  blas)
    run -j "$jobs" -E "$TBLIS|$GSL|$MKL|$CUDA|$STARDUST|$KNOWN_FAILURES|$SERIAL" "$@"
    run -j 1 -R "$SERIAL" "$@"
    ;;
  tblis) run -j "$jobs" -R "$TBLIS" "$@" ;;
  gsl)   run -j "$jobs" -R "$GSL" "$@" ;;
  mkl)   run -j "$jobs" -R "$MKL" "$@" ;;
  # One GPU: run the CUDA tests one at a time.
  cuda)  run -j 1 -R "$CUDA" "$@" ;;
  *)
    echo "Unknown provider: $provider" >&2
    exit 2
    ;;
esac
