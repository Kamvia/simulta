#!/usr/bin/env bash
# File: simulta/scripts/bench.sh
# Head-to-head benchmarks of upstream rayon and simulta on any Linux machine. In every round
# rayon runs first, then simulta, on the same input and thread count. Writes a Markdown report
# with the host description, so results from different machines can be compared.
#
# Usage: scripts/bench.sh [output-dir]      (default bench-results/<UTC timestamp>)
#
# Phases (each can be skipped with SKIP="..."):
#   compat    same rayon program, upstream rayon vs rayon on simulta ([patch]), NUMA auto and off
#   versus    criterion versus_rayon (native simulta API vs rayon) per thread count
#   features  criterion features, NUMA auto and off, all threads
#   arrow     criterion Arrow kernels per thread count
#   arenas    arena CPU accounting and memory budget table
#
# Environment:
#   THREADS        comma-separated thread counts, or "auto" (1, cores per socket, physical cores,
#                  all logical CPUs)                                         default auto
#   ROUNDS         alternating rounds for the compat phase                   default 5
#   MEASURE_SECS   criterion measurement time per benchmark                  default 5
#   WARMUP_SECS    criterion warm-up time per benchmark                      default 2
#   COOLDOWN_SECS  pause between compat runs                                 default 2
#   SKIP           space-separated phases to skip                            default none
#   STRICT=1       abort instead of warning on governor, load or turbo problems
#   SET_GOVERNOR=1 switch to the performance governor for the run (root, restored on exit)
#   BENCH_RUSTFLAGS  RUSTFLAGS for every build, identical for rayon and simulta (default none)
set -euo pipefail
umask 077

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
warn() { if [[ "${STRICT:-0}" == 1 ]]; then die "$*"; else printf 'warning: %s\n' "$*" >&2; fi; }
step() { printf '\n==> %s\n' "$*"; }

[[ $# -le 1 ]] || die "usage: $0 [output-dir]"
[[ "$(uname -s)" == Linux ]] || die "Linux only (reads /proc and /sys for the host description)"
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ -f "$SRC/Cargo.toml" && -d "$SRC/crates/simulta-core" && -f "$SRC/compat/bench/Cargo.toml" ]] ||
    die "$SRC is not a simulta checkout"
OUT="${1:-$SRC/bench-results/$(date -u +%Y%m%dT%H%M%SZ)}"
[[ -e "$OUT" ]] && die "output directory already exists: $OUT"

THREADS="${THREADS:-auto}"
ROUNDS="${ROUNDS:-5}"
MEASURE_SECS="${MEASURE_SECS:-5}"
WARMUP_SECS="${WARMUP_SECS:-2}"
COOLDOWN_SECS="${COOLDOWN_SECS:-2}"
SKIP=" ${SKIP:-} "
BENCH_RUSTFLAGS="${BENCH_RUSTFLAGS:-}"

for v in ROUNDS MEASURE_SECS WARMUP_SECS COOLDOWN_SECS; do
    [[ "${!v}" =~ ^[0-9]{1,4}$ ]] || die "$v must be a non-negative integer"
done
[[ "$ROUNDS" -ge 1 && "$MEASURE_SECS" -ge 1 ]] || die "ROUNDS and MEASURE_SECS must be at least 1"
[[ "$THREADS" == auto || "$THREADS" =~ ^[0-9]{1,4}(,[0-9]{1,4})*$ ]] ||
    die "THREADS must be 'auto' or a comma-separated list of numbers"
for phase in $SKIP; do
    [[ "$phase" =~ ^(compat|versus|features|arrow|arenas)$ ]] || die "unknown phase in SKIP: $phase"
done
[[ "$BENCH_RUSTFLAGS" =~ ^[A-Za-z0-9=_,.+\ -]*$ ]] || die "BENCH_RUSTFLAGS contains unexpected characters"
skipped() { [[ "$SKIP" == *" $1 "* ]]; }

for tool in cargo rustc git python3 lscpu; do
    command -v "$tool" >/dev/null || die "missing required tool: $tool"
done

mkdir -p "$OUT/raw" "$OUT/compat"
OUT="$(cd -- "$OUT" && pwd -P)"
export CARGO_TARGET_DIR="$OUT/target"
export RUSTFLAGS="$BENCH_RUSTFLAGS"
export CARGO_TERM_COLOR=never
LOGICAL="$(nproc --all)"

# ---------------------------------------------------------------- host
step "host"
sockets="$(lscpu -p=SOCKET | grep -v '^#' | sort -u | wc -l)"
physical="$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)"
per_socket=$(( physical / (sockets > 0 ? sockets : 1) ))
if [[ "$THREADS" == auto ]]; then
    THREADS="$(printf '%s\n' 1 "$per_socket" "$physical" "$LOGICAL" | awk '$1>0' | sort -n -u | paste -sd,)"
fi
IFS=',' read -r -a TLIST <<< "$THREADS"
for t in "${TLIST[@]}"; do
    [[ "$t" -ge 1 && "$t" -le "$LOGICAL" ]] || die "thread count $t outside 1..$LOGICAL"
done
TMAX="$(printf '%s\n' "${TLIST[@]}" | sort -n | tail -n1)"

read_sys() { cat "$1" 2>/dev/null || echo unknown; }
governor="$(read_sys /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
restore_governor() {
    [[ -n "${ORIG_GOVERNOR:-}" ]] || return 0
    for g in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do
        echo "$ORIG_GOVERNOR" > "$g" 2>/dev/null || true
    done
}
if [[ "${SET_GOVERNOR:-0}" == 1 && "$governor" != performance && "$governor" != unknown ]]; then
    [[ "$(id -u)" == 0 ]] || die "SET_GOVERNOR=1 needs root"
    ORIG_GOVERNOR="$governor"
    trap restore_governor EXIT
    for g in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do echo performance > "$g"; done
    governor=performance
fi

{
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if git -C "$SRC" rev-parse --git-dir >/dev/null 2>&1; then
        echo "simulta_commit=$(git -C "$SRC" rev-parse --short HEAD)"
        echo "simulta_dirty=$(git -C "$SRC" status --porcelain | grep -q . && echo yes || echo no)"
    else
        echo "simulta_commit=unknown (not a git checkout)"
        echo "simulta_dirty=unknown"
    fi
    echo "kernel=$(uname -sr)"
    echo "rustc=$(rustc -V)"
    echo "rustflags=${BENCH_RUSTFLAGS:-none}"
    echo "cpu_model=$(lscpu | awk -F: '/^Model name/ {sub(/^ +/, "", $2); print $2; exit}')"
    echo "sockets=$sockets"
    echo "physical_cores=$physical"
    echo "logical_cpus=$LOGICAL"
    echo "numa_nodes=$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l)"
    echo "memory_gib=$(awk '/MemTotal/ {printf "%.0f", $2 / 1048576}' /proc/meminfo)"
    echo "governor=$governor"
    echo "boost=$(read_sys /sys/devices/system/cpu/cpufreq/boost)"
    echo "no_turbo=$(read_sys /sys/devices/system/cpu/intel_pstate/no_turbo)"
    echo "smt=$(read_sys /sys/devices/system/cpu/smt/active)"
    echo "thp=$(read_sys /sys/kernel/mm/transparent_hugepage/enabled)"
    echo "numa_balancing=$(read_sys /proc/sys/kernel/numa_balancing)"
    echo "threads=$THREADS"
    echo "rounds=$ROUNDS"
    echo "measure_secs=$MEASURE_SECS"
} > "$OUT/host.env"
cat "$OUT/host.env"
lscpu > "$OUT/raw/lscpu.txt"
command -v numactl >/dev/null && { numactl --hardware > "$OUT/raw/numactl.txt" 2>&1 || true; }

[[ "$governor" == performance ]] || warn "CPU governor is '$governor', not 'performance' (try SET_GOVERNOR=1 as root)"
[[ "$(read_sys /sys/devices/system/cpu/cpufreq/boost)" != 1 ]] || warn "turbo boost is on; clocks will vary with load"
[[ "$sockets" -ge 2 ]] || printf 'note: single socket; NUMA auto and off should match\n' >&2
load="$(cut -d' ' -f1 /proc/loadavg)"
python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) < 0.5 else 1)' "$load" ||
    warn "load average is $load; stop other work for stable numbers"

# ---------------------------------------------------------------- build
step "build (identical flags for rayon and simulta)"
(cd "$SRC" && cargo bench --workspace --no-run --quiet)
COMPAT="$SRC/compat"
PATCH=(--config "patch.crates-io.rayon.path=\"$COMPAT/rayon\""
       --config "patch.crates-io.rayon-core.path=\"$COMPAT/rayon-core\"")
if ! skipped compat; then
    (cd "$COMPAT/bench" && cargo build --quiet --release --target-dir "$OUT/build-rayon")
    (cd "$COMPAT/bench" && cargo build --quiet --release --target-dir "$OUT/build-simulta" "${PATCH[@]}")
    BIN_RAYON="$OUT/build-rayon/release/compat-bench"
    BIN_SIMULTA="$OUT/build-simulta/release/compat-bench"
    [[ -x "$BIN_RAYON" && -x "$BIN_SIMULTA" ]] || die "compat build failed"
    cmp -s "$BIN_RAYON" "$BIN_SIMULTA" && die "compat builds are identical; the [patch] was not applied"
    rayon_version="$(cd "$COMPAT/bench" && cargo tree --quiet -i rayon --depth 0 2>/dev/null | head -n1 || true)"
    echo "rayon_upstream=${rayon_version:-unknown}" >> "$OUT/host.env"
fi

criterion() {
    # criterion <log> <cargo bench args...> -- <criterion args...>
    local log="$1"; shift
    (cd "$SRC" && cargo bench --quiet "$@") 2>&1 | tee "$OUT/raw/$log.log" | grep -vE '^(Benchmarking|\s*$)' || true
}
CRIT=(--warm-up-time "$WARMUP_SECS" --measurement-time "$MEASURE_SECS" --noplot)

# ---------------------------------------------------------------- compat: rayon first, then simulta
if ! skipped compat; then
    for t in "${TLIST[@]}"; do
        step "compat, $t threads: $ROUNDS rounds of rayon, then simulta with NUMA auto and off"
        for r in $(seq 1 "$ROUNDS"); do
            RAYON_NUM_THREADS="$t" "$BIN_RAYON" > "$OUT/compat/rayon.t$t.r$r"
            sleep "$COOLDOWN_SECS"
            # Alternate the two simulta runs so neither always follows rayon directly.
            if (( r % 2 )); then order=(auto off); else order=(off auto); fi
            for numa in "${order[@]}"; do
                RAYON_NUM_THREADS="$t" SIMULTA_NUMA="$numa" "$BIN_SIMULTA" > "$OUT/compat/simulta_$numa.t$t.r$r"
                sleep "$COOLDOWN_SECS"
            done
            printf '  round %d/%d done\n' "$r" "$ROUNDS"
        done
    done
fi

# ---------------------------------------------------------------- native API vs rayon
if ! skipped versus; then
    for t in "${TLIST[@]}"; do
        step "versus_rayon, $t threads, NUMA auto"
        RAYON_NUM_THREADS="$t" SIMULTA_NUM_THREADS="$t" SIMULTA_NUMA=auto \
            criterion "versus-t$t-auto" -p simulta --bench versus_rayon -- "${CRIT[@]}" --save-baseline "t${t}_auto"
    done
    step "versus_rayon, $TMAX threads, NUMA off"
    RAYON_NUM_THREADS="$TMAX" SIMULTA_NUM_THREADS="$TMAX" SIMULTA_NUMA=off \
        criterion "versus-t$TMAX-off" -p simulta --bench versus_rayon -- "${CRIT[@]}" --save-baseline "t${TMAX}_off"
fi

if ! skipped features; then
    for numa in auto off; do
        step "features, $TMAX threads, NUMA $numa"
        RAYON_NUM_THREADS="$TMAX" SIMULTA_NUM_THREADS="$TMAX" SIMULTA_NUMA="$numa" \
            criterion "features-$numa" -p simulta --bench features -- "${CRIT[@]}" --save-baseline "features_$numa"
    done
fi

if ! skipped arrow; then
    step "arrow kernels at $THREADS threads"
    SIMULTA_BENCH_THREADS="$THREADS" SIMULTA_NUMA=auto \
        criterion arrow -p simulta-arrow --bench kernels -- "${CRIT[@]}" --save-baseline arrow
fi

if ! skipped arenas; then
    step "arenas"
    (cd "$SRC" && SIMULTA_NUM_THREADS="$TMAX" cargo bench --quiet -p simulta --bench arenas 2>/dev/null) |
        tee "$OUT/raw/arenas.md"
fi

# ---------------------------------------------------------------- report
step "report"
python3 -I - "$OUT" <<'PY'
import glob
import json
import math
import os
import re
import statistics
import sys

out = sys.argv[1]
host = dict(l.rstrip("\n").split("=", 1) for l in open(os.path.join(out, "host.env")) if "=" in l)
threads = [int(t) for t in host["threads"].split(",")]
tmax = max(threads)


def fmt(ns):
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= scale:
            return f"{ns / scale:.2f} {unit}"
    return f"{ns:.1f} ns"


def threads_label(t):
    return f"{t} thread" if t == 1 else f"{t} threads"


def verdict(ratio):
    if ratio is None:
        return "-"
    if ratio >= 1.03:
        return f"**{ratio:.2f}x faster**"
    if ratio <= 1 / 1.03:
        return f"{1 / ratio:.2f}x slower"
    return "equal"


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


doc = [f"# simulta vs rayon: {host.get('cpu_model', 'unknown CPU')}", "", "## Environment", "", "| Item | Value |", "|---|---|"]
for key, label in (
    ("cpu_model", "CPU"), ("sockets", "Sockets"), ("physical_cores", "Physical cores"),
    ("logical_cpus", "Logical CPUs"), ("numa_nodes", "NUMA nodes"), ("memory_gib", "Memory (GiB)"),
    ("kernel", "OS"), ("governor", "Governor"), ("boost", "Turbo boost"), ("smt", "SMT"),
    ("thp", "Transparent huge pages"), ("numa_balancing", "Kernel NUMA balancing"),
    ("rustc", "Compiler"), ("rustflags", "RUSTFLAGS"), ("rayon_upstream", "Upstream rayon"),
    ("simulta_commit", "simulta commit"), ("simulta_dirty", "Uncommitted changes"), ("date_utc", "Date (UTC)"),
):
    doc.append(f"| {label} | {host.get(key, 'unknown')} |")
doc.append("")
summary = []

# ---- compat
compat_dir = os.path.join(out, "compat")
runs = {}
for path in glob.glob(os.path.join(compat_dir, "*.t*.r*")):
    m = re.match(r"(rayon|simulta_auto|simulta_off)\.t(\d+)\.r(\d+)$", os.path.basename(path))
    if not m:
        continue
    kind, t = m.group(1), int(m.group(2))
    with open(path) as f:
        values = {k: float(v) for k, v in (l.rstrip("\n").split("\t") for l in f if "\t" in l) if k != "threads"}
    for name, us in values.items():
        runs.setdefault((t, name), {}).setdefault(kind, []).append(us)

if runs:
    doc += ["## Same rayon program: upstream rayon vs rayon on simulta", "",
            f"Each round runs upstream rayon first, then rayon on simulta with NUMA placement on and off (alternating which goes first). "
            f"Values are the median over {host['rounds']} rounds of per-run medians; spread is (max - min) / median "
            "across rounds. Ratio is rayon time / simulta time.", ""]
    for t in threads:
        names = [n for (tt, n) in runs if tt == t]
        if not names:
            continue
        order = []
        with open(sorted(glob.glob(os.path.join(compat_dir, f"rayon.t{t}.r*")))[0]) as f:
            order = [l.split("\t")[0] for l in f if "\t" in l and not l.startswith("threads")]
        doc += [f"### {threads_label(t)}", "",
                "| Workload | rayon | spread | simulta, NUMA auto | spread | vs rayon | simulta, NUMA off | vs rayon |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        ratios = []
        for name in order:
            k = runs[(t, name)]
            med = {kind: statistics.median(v) for kind, v in k.items()}
            spr = {kind: f"{(max(v) - min(v)) / statistics.median(v) * 100:.1f}%" if len(v) > 1 else "-"
                   for kind, v in k.items()}
            ra = med["rayon"] / med["simulta_auto"] if "simulta_auto" in med else None
            ro = med["rayon"] / med["simulta_off"] if "simulta_off" in med else None
            ratios.append(ra)
            doc.append(
                f"| {name} | {med['rayon']:,.1f} µs | {spr['rayon']} | {med.get('simulta_auto', 0):,.1f} µs | "
                f"{spr.get('simulta_auto', '-')} | {verdict(ra)} | {med.get('simulta_off', 0):,.1f} µs | {verdict(ro)} |"
            )
        g = geomean(ratios)
        doc += ["", f"Geometric mean, NUMA auto: {verdict(g)}.", ""]
        summary.append(f"| rayon program on simulta | {t} | {verdict(g)} |")

# ---- criterion
crit = os.path.join(out, "target", "criterion")
results = {}
for dirpath, _, files in os.walk(crit):
    if "estimates.json" not in files or "benchmark.json" not in files:
        continue
    baseline = os.path.basename(dirpath)
    if baseline in ("new", "base", "change"):
        continue
    with open(os.path.join(dirpath, "benchmark.json")) as f:
        full_id = json.load(f)["full_id"]
    with open(os.path.join(dirpath, "estimates.json")) as f:
        mean = json.load(f)["mean"]
    ci = mean["confidence_interval"]
    results.setdefault(baseline, {})[full_id] = (mean["point_estimate"], ci["lower_bound"], ci["upper_bound"])


def cell(e):
    return "-" if e is None else f"{fmt(e[0])} ± {(e[2] - e[1]) / 2 / e[0] * 100:.1f}%"


def split_id(full_id):
    parts = full_id.split("/")
    group, func, param = parts[0], parts[1] if len(parts) > 1 else "", "/".join(parts[2:])
    return group, func, param


def versus(baseline, title):
    res = results.get(baseline)
    if not res:
        return None
    cases = {}
    for full_id, e in res.items():
        group, func, param = split_id(full_id)
        cases.setdefault((group, param), {})[func] = e
    lines = [f"### {title}", "", "| Benchmark | rayon | simulta | vs rayon |", "|---|---:|---:|---:|"]
    ratios = []
    for (group, param) in sorted(cases):
        funcs = cases[(group, param)]
        base_name = next((f for f in funcs if f.startswith("rayon")), None)
        if base_name is None:
            continue
        base = funcs[base_name]
        for fn in sorted(f for f in funcs if f.startswith("simulta")):
            r = base[0] / funcs[fn][0]
            ratios.append(r)
            label = f"{group}/{fn}" + (f"/{param}" if param else "")
            lines.append(f"| `{label}` | {cell(base)} | {cell(funcs[fn])} | {verdict(r)} |")
    g = geomean(ratios)
    lines += ["", f"Geometric mean: {verdict(g)}.", ""]
    return "\n".join(lines), g


section = []
for t in threads:
    v = versus(f"t{t}_auto", f"{threads_label(t)}, NUMA auto")
    if v:
        section.append(v[0])
        summary.append(f"| native API | {t} | {verdict(v[1])} |")
v = versus(f"t{tmax}_off", f"{threads_label(tmax)}, NUMA off")
if v:
    section.append(v[0])
    summary.append(f"| native API, NUMA off | {tmax} | {verdict(v[1])} |")
if section:
    doc += ["## Native simulta API vs rayon (criterion)", "",
            "Criterion means with the half-width of the 95% confidence interval. Ratio is rayon time / simulta time.",
            ""] + section

fa, fo = results.get("features_auto", {}), results.get("features_off", {})
if fa or fo:
    note = " With one NUMA node both settings build the same pool, so differences are noise." if host.get("numa_nodes") == "1" else ""
    doc += ["## Features", "", f"{threads_label(tmax)}. Ratio is NUMA off time / NUMA auto time.{note}", "",
            "| Benchmark | NUMA auto | NUMA off | NUMA gain |", "|---|---:|---:|---:|"]
    for full_id in sorted(set(fa) | set(fo)):
        a, o = fa.get(full_id), fo.get(full_id)
        doc.append(f"| `{full_id}` | {cell(a)} | {cell(o)} | {verdict(o[0] / a[0]) if a and o else '-'} |")
    doc.append("")

arrow = results.get("arrow", {})
if arrow:
    rows, cols = {}, []
    for full_id, e in arrow.items():
        parts = full_id.split("/")
        if len(parts) < 3:
            continue
        workers, kernel = parts[1], "/".join(parts[2:])
        rows.setdefault(kernel, {})[workers] = e
        if workers not in cols:
            cols.append(workers)
    cols.sort(key=lambda c: (c.startswith("all"), int(c.split("_")[0]) if c.split("_")[0].isdigit() else 0))
    doc += ["## Arrow kernels by worker count", "", "| Kernel | " + " | ".join(cols) + " | scaling |",
            "|---|" + "---:|" * (len(cols) + 1)]
    for kernel in sorted(rows):
        r = rows[kernel]
        first, last = r.get(cols[0]), r.get(cols[-1])
        scale = f"{first[0] / last[0]:.1f}x" if first and last else "-"
        doc.append(f"| `{kernel}` | " + " | ".join(cell(r.get(c)) for c in cols) + f" | {scale} |")
    doc.append("")

arenas = os.path.join(out, "raw", "arenas.md")
if os.path.exists(arenas) and os.path.getsize(arenas):
    doc += ["## Arenas", "", open(arenas).read().strip(), ""]

if summary:
    doc[doc.index("## Environment"):doc.index("## Environment")] = [
        "## Summary", "", "| Comparison | Threads | simulta vs rayon |", "|---|---:|---:|"] + summary + [""]

path = os.path.join(out, "report.md")
with open(path, "w") as f:
    f.write("\n".join(doc).rstrip() + "\n")
print(path)
PY

printf '\nDone. Report: %s/report.md\n' "$OUT"
