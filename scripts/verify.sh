#!/usr/bin/env bash
# File: simulta/scripts/verify.sh
# Local verification (no CI). Usage: scripts/verify.sh [quick|full]
#   quick: fmt, clippy, tests, MSRV build; rayon-core compat suite
#   full:  quick + rayon's full test suite on the compat core + repeated test runs + Miri +
#          loom + fuzzing (needs a nightly toolchain with the miri component and cargo-fuzz)
set -euo pipefail

MODE="${1:-quick}"
STRESS_RUNS="${STRESS_RUNS:-20}"
FUZZ_SECONDS="${FUZZ_SECONDS:-60}"
MIRI_SEEDS="${MIRI_SEEDS:-0..8}"

cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$1"; }

step "rustfmt"
cargo fmt --all -- --check

step "clippy"
cargo clippy --workspace --all-targets --all-features -- -D warnings

step "tests"
cargo test --workspace --quiet

# MSRV: the declared rust-version must actually compile (core workspace and compat core).
MSRV="$(sed -n 's/^rust-version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)"
if rustup toolchain list | grep -q "^${MSRV}-"; then
    step "msrv ${MSRV}"
    cargo "+${MSRV}" check --workspace --all-targets --quiet
    (cd compat && cargo "+${MSRV}" check -p rayon-core --all-targets --quiet)
else
    printf '\nmsrv %s toolchain missing: rustup toolchain install %s --profile minimal\n' "$MSRV" "$MSRV" >&2
    exit 1
fi

# compat/: upstream rayon unchanged on a rayon-core implemented with simulta-core. Only the
# rayon-core crate is ours, so only it is formatted and linted; the vendored rayon must stay
# byte-identical to the release it claims to be.
step "compat: rayon-core (fmt, clippy, tests incl. upstream rayon-core suites)"
(
    cd compat
    cargo fmt -p rayon-core -- --check
    cargo clippy -p rayon-core --all-targets -- -D warnings
    cargo test -p rayon-core --quiet
)
upstream="$(ls -d "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*/rayon-1.12.0 2>/dev/null | head -n 1 || true)"
if [[ -n "$upstream" ]]; then
    step "compat: vendored rayon matches rayon 1.12.0"
    diff -r "$upstream/src" compat/rayon/src
    diff -r "$upstream/tests" compat/rayon/tests
    diff "$upstream/Cargo.toml" compat/rayon/Cargo.toml
fi

if [[ "$MODE" != "full" ]]; then
    exit 0
fi

step "compat: rayon's full test suite on the simulta core"
(cd compat && cargo test -p rayon --quiet)

step "repeated test runs (${STRESS_RUNS})"
for i in $(seq 1 "$STRESS_RUNS"); do
    cargo test --workspace --quiet > /dev/null 2>&1 || { echo "failed on run $i"; cargo test --workspace --quiet; exit 1; }
done

# Tree Borrows: crossbeam-epoch violates the experimental Stacked Borrows rules.
# Leaks: crossbeam-epoch's global collector is never freed by design.
step "miri (seeds ${MIRI_SEEDS})"
MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-tree-borrows -Zmiri-ignore-leaks -Zmiri-many-seeds=${MIRI_SEEDS}" \
    cargo +nightly miri test -p simulta-core --test miri
MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-tree-borrows -Zmiri-ignore-leaks -Zmiri-many-seeds=${MIRI_SEEDS}" \
    cargo +nightly miri test -p simulta-iter --test miri

step "loom"
RUSTFLAGS="--cfg loom" cargo test -p simulta-core --release --lib loom

step "fuzz (${FUZZ_SECONDS}s per target)"
(
    cd fuzz
    for target in windows_topology cpu_list keyed_restore stage_path; do
        cargo +nightly fuzz run "$target" -- -max_total_time="$FUZZ_SECONDS" -rss_limit_mb=1024
    done
)

printf '\nAll checks passed.\n'
