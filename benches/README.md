# benches crate

## Frame latency benchmark

`benches/frame_latency.rs` measures the interval from the `frame_needed`
call to the `new_web_content_layers` callback for two animated adaptations of
the startup demo: `pages/frame_latency.html` (image layers, a 2D canvas, a
moving element, and a static same-origin child frame) and
`pages/frame_latency_webgpu.html` (the same page plus a WebGPU canvas
drawing a triangle through a uniform buffer each frame). The two benchmark
cases run in separate engine instances and report separate metrics, so the
general frame latency and the WebGPU canvas cost are measured separately; a
per-frame WebGPU object leak or page repaint shows up in the WebGPU case's
RSS growth and frame latency. A CoreVideo display link drives `frame_needed` at
the display refresh rate on macOS, with a 60 Hz timer as the fallback when no
display is available. The run always fails when the animation stops or a
content frame re-renders no root layer. Frames over the display budget, missed
refreshes, and deadline compositions are printed after each run without gating
on timing.

The benchmark samples the resident set of the benchmark's whole process tree
after warm-up and after every 60-frame batch. p50, p95, p99 and max frame
latency, peak process-tree RSS, and RSS growth are published as separate
CodSpeed benchmarks because the walltime instrument only uploads timings. The
run fails when process-tree RSS grows by more than 64 MiB over the measured
run, exceeds its warm-up baseline by more than 128 MiB, when the process-tree
snapshot cannot be taken, or when helper processes remain alive after the
provider shuts down. A local `cargo bench` run prints Criterion's change
against the previous local run together with the per-frame distribution and
process-tree memory summary.

On macOS the monitor samples the process tree by running `ps`.  A Seatbelt
sandbox that denies executing setuid binaries rejects `/bin/ps` with
`Operation not permitted` even when its path is allowed; install a non-setuid
signed copy ahead of `/bin` on `PATH` or run the benchmark outside the sandbox:

```bash
cp /bin/ps ~/.local/bin/ps
chmod 755 ~/.local/bin/ps
codesign --force --sign - ~/.local/bin/ps
```

The copy is enough because the monitor only samples processes owned by the same
user.

Build the helper executables in release mode first, then run the benchmark;
`cargo bench` does not rebuild them. On macOS the default build uses V8,
IOSurface, AVFoundation and the CoreVideo display link:

```bash
cargo build --release --locked -p content -p graphics -p net
cargo bench -p benches --bench frame_latency
```

On Linux, content is built with the Boa backend because the V8 backend build
is limited to aarch64-apple-darwin, and the graphics process uses the
cross-platform CPU readback path, GStreamer and software Vulkan (lavapipe):

```bash
cargo build --release --locked --no-default-features --features boa,media -p content
cargo build --release --locked -p graphics -p net
cargo bench -p benches --bench frame_latency
```

The Linux configuration also builds on macOS, which exercises the Boa content
backend, the CPU readback surface backend and the timer pacer locally:

```bash
cargo build --release --locked --no-default-features --features boa,media -p content
cargo build --release --locked -p graphics --features cpu_readback
cargo build --release --locked -p net
FRAME_LATENCY_PACER=timer cargo bench -p benches --bench frame_latency
```

`FRAME_LATENCY_PACER=timer` selects the timer pacer on macOS instead of the
CoreVideo display link. The benchmark initializes `env_logger`, so `RUST_LOG`
surfaces the user-agent and helper-process logs of a run.

The CodSpeed walltime path compiles the benchmark with its patched Criterion
(`cargo codspeed build -m walltime -p benches --bench frame_latency`), then
runs it (`cargo codspeed run -m walltime -p benches --bench frame_latency`).
Only the `run` command starts the engine and its helper processes. Set
`CODSPEED_ENV=1` on a local run so the synthetic latency/memory metrics are
written to the CodSpeed results directory, matching what the CI action does.
The memory path builds and runs the same benchmark with `-m memory`: the
benchmark takes the Criterion `.iter` path instead of `.iter_custom`, and
CodSpeed's eBPF memory instrument tracks the whole process tree's allocations
and peak RSS.

## WPT run benchmark

`benches/wpt_run.rs` runs the default WPT selection through
`target/release/formal-web-wpt` once and reports the elapsed time per executed
test to CodSpeed. Dividing by the executed test count keeps the benchmark's
baseline comparable when tests are added to the default selection. Build the
runner, embedder, and helper processes first; the benchmark launches them from
`target/release`. On Linux use the Boa backend for content and build the
embedder, because the V8 backend build is limited to aarch64-apple-darwin. It
fails when the runner exits non-zero, so unexpected WPT results fail the job.
Passing tests are not printed; a failing run prints the failure lines and
messages only.

A monitor thread samples the resident set of the benchmark's whole process
tree every 500 ms, uses the first sample at least 5 seconds in as the settled
baseline, and publishes the peak RSS and post-settle growth as separate
CodSpeed benchmarks next to the per-test time. The run fails when post-settle
RSS growth exceeds 128 MiB or when any process it saw is still alive after the
runner exits; the WPT runner also kills the browser's process group on
teardown so helper processes exit with it. The benchmark prints the per-test
time, its change against the previous local run, and the process-tree memory
summary. Set `CODSPEED_ENV=1` on a local run so the metrics are written to the
CodSpeed results directory, matching what the CI action does.

On macOS the process-tree monitor runs `ps`; if `/bin/ps` is rejected with
`Operation not permitted` inside a sandbox, follow the non-setuid `ps`
workaround above or run the benchmark outside the sandbox.

```bash
# macOS default fast path (V8, IOSurface, AVFoundation)
cargo build --release --locked -p content -p graphics -p net -p embedder -p wpt_runner
cargo bench -p benches --bench wpt_run

# Linux cross-platform path (Boa, CPU readback, GStreamer, software Vulkan)
cargo build --release --locked --no-default-features --features boa,media -p content
cargo build --release --locked -p graphics -p net -p embedder -p wpt_runner
cargo bench -p benches --bench wpt_run
```

On Linux the embedder's winit event loop requires an X display, so the CI job
starts `Xvfb` and sets `DISPLAY` before running the benchmark.

## CodSpeed CI job

The `Benchmarks` job in `.github/workflows/codspeed.yml` builds both the
frame and WPT walltime benchmarks and runs each benchmark and mode (frame
walltime, frame memory, WPT walltime) in its own CodSpeed action invocation on
the CodSpeed macro runner `codspeed-macro-x64-ryzen-9950x-ubuntu-24-04` on
push to `main`, on pull requests, and on manual `workflow_dispatch`. Keep that
runner label fixed so CodSpeed compares against the same machine over time.
The job fails when a benchmark or its memory/teardown assertions fail, and
CodSpeed reports the performance comparison check against the branch baseline.
