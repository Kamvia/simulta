#!/usr/bin/env bash
# File: simulta/scripts/bench-compat.sh
# Runs compat/bench against upstream rayon and against rayon on simulta (via `[patch]`) and
# prints a Markdown table. Usage: scripts/bench-compat.sh [rounds]   (default 3)
set -euo pipefail
cd "$(dirname "$0")/../compat/bench"
ROUNDS="${1:-3}"
[[ "$ROUNDS" =~ ^[0-9]+$ && "$ROUNDS" -ge 1 ]] || { echo "rounds must be a positive integer" >&2; exit 1; }
COMPAT="$(cd .. && pwd)"
PATCH=(--config "patch.crates-io.rayon.path=\"$COMPAT/rayon\"" --config "patch.crates-io.rayon-core.path=\"$COMPAT/rayon-core\"")
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

cargo build -q --release --target-dir "$OUT/upstream"
cargo build -q --release --target-dir "$OUT/simulta" "${PATCH[@]}"
# Alternate the two builds so machine drift affects both equally.
for round in $(seq 1 "$ROUNDS"); do
    "$OUT/upstream/release/compat-bench" > "$OUT/upstream.$round"
    "$OUT/simulta/release/compat-bench" > "$OUT/simulta.$round"
done

python3 -I - "$OUT" "$ROUNDS" << 'PY'
import statistics
import sys

out, rounds = sys.argv[1], int(sys.argv[2])


def load(kind):
    runs = []
    for r in range(1, rounds + 1):
        with open(f"{out}/{kind}.{r}") as f:
            runs.append(dict(line.rstrip("\n").split("\t") for line in f if "\t" in line))
    return runs


up, ts = load("upstream"), load("simulta")
print(f"Threads: {up[0]['threads']}. Median of {rounds} alternating rounds, each itself a median.\n")
print("| Workload | rayon (upstream) | rayon on simulta | Ratio |")
print("|---|---:|---:|---:|")
for name in up[0]:
    if name == "threads":
        continue
    a = statistics.median(float(r[name]) for r in up)
    b = statistics.median(float(r[name]) for r in ts)
    ratio = a / b
    verdict = f"{ratio:.2f}x faster" if ratio >= 1.05 else (f"{1 / ratio:.2f}x slower" if ratio <= 0.95 else "equal")
    print(f"| {name} | {a:,.1f} us | {b:,.1f} us | {verdict} |")
PY
