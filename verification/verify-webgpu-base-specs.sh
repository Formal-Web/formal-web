#!/usr/bin/env bash
set -euo pipefail

# Runs every WebGPU base (non-trace) TLA+ configuration under
# verification/tla_specs with the bundled TLA+ Toolbox jar.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TLA2TOOLS_JAR="${FORMAL_WEB_TLA2TOOLS_JAR:-/Applications/TLA+ Toolbox.app/Contents/Eclipse/tla2tools.jar}"
TLC_WORKERS="${FORMAL_WEB_TLC_WORKERS:-8}"
SPEC_DIR="$ROOT/verification/tla_specs"

if [[ ! -f "$TLA2TOOLS_JAR" ]]; then
    echo "missing TLA+ Toolbox jar: $TLA2TOOLS_JAR" >&2
    exit 1
fi

JAVA_BIN="java"
if [[ -n "${JAVA_HOME:-}" && -x "$JAVA_HOME/bin/java" ]]; then
    JAVA_BIN="$JAVA_HOME/bin/java"
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/formal-web-verify-base.XXXXXX")"
cleanup() {
    rm -rf "$WORK_DIR"
}
trap cleanup EXIT

configs=()
for cfg in "$SPEC_DIR"/WebGPU*.cfg; do
    name="$(basename "$cfg")"
    case "$name" in
        *Trace.cfg) continue ;;
    esac
    configs+=("$name")
done

for name in "${configs[@]}"; do
    stem="${name%.cfg}"
    module=""
    for tla in "$SPEC_DIR"/*.tla; do
        tname="$(basename "$tla" .tla)"
        case "$tname" in
            *Trace) continue ;;
        esac
        case "$stem" in
            "$tname"*)
                if (( ${#tname} > ${#module} )); then
                    module="$tname"
                fi
                ;;
        esac
    done
    if [[ -z "$module" ]]; then
        echo "cannot determine base module for configuration $name" >&2
        exit 1
    fi

    run_dir="$WORK_DIR/${stem}"
    mkdir -p "$run_dir"
    cp "$SPEC_DIR"/*.tla "$SPEC_DIR"/*.cfg "$run_dir/"

    echo "checking $name ($module)..."
    if ! (cd "$run_dir" && "$JAVA_BIN" -XX:+UseParallelGC -jar "$TLA2TOOLS_JAR" \
        -deadlock -workers "$TLC_WORKERS" -config "$name" "$module") \
        >"$run_dir/tlc.log" 2>&1; then
        echo "FAIL $name" >&2
        tail -n 80 "$run_dir/tlc.log" >&2 || true
        exit 1
    fi
    echo "CHECK $name ... OK"
done

echo "All base configurations verified successfully"
