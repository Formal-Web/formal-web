use clap::Args;
use log::error;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::{
    BrowserProcess, RunnerBuildProfile, WebDriverSession, ensure_browser_executable,
    pick_unused_port, repo_root, temp_dir_path,
};

const CTS_RUNNER_HTML: &str = include_str!("cts_runner.html");
const DEFAULT_CTS_ROOT: &str = "scratchpad/cts";
const DEFAULT_CTS_TIMEOUT_MS: u64 = 30_000;
const CTS_POLL_INTERVAL: Duration = Duration::from_millis(100);
const CTS_PROGRESS_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Args, Debug)]
pub struct CtsArgs {
    /// CTS query (for example `webgpu:api,validation:*`).
    #[arg(value_name = "QUERY")]
    query: Option<String>,

    /// Path to the WebGPU CTS checkout containing the built `out/` directory.
    #[arg(long, value_name = "PATH")]
    cts_root: Option<PathBuf>,

    /// Per-test-case timeout in milliseconds.
    #[arg(long, default_value_t = DEFAULT_CTS_TIMEOUT_MS)]
    case_timeout_ms: u64,

    /// Stop the whole run after this many milliseconds (0 disables the limit).
    #[arg(long, default_value_t = 0)]
    timeout_ms: u64,

    /// Maximum number of test cases to execute (0 runs all matching cases).
    #[arg(long, default_value_t = 0)]
    limit: usize,

    /// Stop at the first failing test case.
    #[arg(long)]
    failfast: bool,

    /// Write one JSON result object per line to this path.
    #[arg(long, value_name = "PATH")]
    output: Option<PathBuf>,

    /// Show the browser window.
    #[arg(long)]
    headed: bool,

    /// Use the debug browser build.
    #[arg(long)]
    debug_build: bool,
}

struct CtsServerState {
    result_count: usize,
    results: BufWriter<File>,
}

impl CtsServerState {
    fn write_result(&mut self, body: &str) -> Result<(), String> {
        self.results
            .write_all(body.as_bytes())
            .and_then(|_| self.results.write_all(b"\n"))
            .and_then(|_| self.results.flush())
            .map_err(|error| format!("failed to write CTS result line: {error}"))?;
        self.result_count += 1;
        Ok(())
    }
}

struct CtsServer {
    port: u16,
    cts_root: PathBuf,
    state: Arc<std::sync::Mutex<CtsServerState>>,
    stop: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl CtsServer {
    fn start(cts_root: PathBuf, output_path: PathBuf) -> Result<Self, String> {
        let output_parent = output_path
            .parent()
            .ok_or_else(|| format!("CTS output path has no parent: {}", output_path.display()))?;
        fs::create_dir_all(output_parent)
            .map_err(|error| format!("failed to create {}: {error}", output_parent.display()))?;
        let output_file = File::create(&output_path)
            .map_err(|error| format!("failed to create {}: {error}", output_path.display()))?;
        let state = Arc::new(std::sync::Mutex::new(CtsServerState {
            result_count: 0,
            results: BufWriter::new(output_file),
        }));
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .map_err(|error| format!("failed to bind CTS HTTP server: {error}"))?;
        let port = listener
            .local_addr()
            .map_err(|error| format!("failed to read CTS HTTP server address: {error}"))?
            .port();
        listener
            .set_nonblocking(true)
            .map_err(|error| format!("failed to set CTS HTTP listener nonblocking: {error}"))?;
        let stop = Arc::new(AtomicBool::new(false));
        let accept_thread = {
            let stop = Arc::clone(&stop);
            let root = cts_root.clone();
            thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _address)) => {
                            let root = root.clone();
                            thread::spawn(move || {
                                if let Err(error) = handle_cts_connection(stream, &root) {
                                    error!("[cts-runner] HTTP request failed: {error}");
                                }
                            });
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(error) => {
                            error!("[cts-runner] HTTP accept failed: {error}");
                            thread::sleep(Duration::from_millis(5));
                        }
                    }
                }
            })
        };
        Ok(Self {
            port,
            cts_root,
            state,
            stop,
            accept_thread: Some(accept_thread),
        })
    }

    fn runner_url(&self, query: &str, args: &CtsArgs) -> String {
        let encoded_query = percent_encode_query(query);
        format!(
            "http://127.0.0.1:{}/runner.html?q={encoded_query}&limit={}&failfast={}&caseTimeoutMs={}",
            self.port,
            args.limit,
            if args.failfast { "1" } else { "0" },
            args.case_timeout_ms
        )
    }
}

impl Drop for CtsServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.accept_thread.take()
            && handle.join().is_err()
        {
            error!("[cts-runner] HTTP accept thread panicked");
        }
    }
}

fn percent_encode_query(query: &str) -> String {
    let mut encoded = String::new();
    for byte in query.bytes() {
        match byte {
            b'A'..=b'Z'
            | b'a'..=b'z'
            | b'0'..=b'9'
            | b'-'
            | b'_'
            | b'.'
            | b'~'
            | b','
            | b':'
            | b'*'
            | b'='
            | b'/' => encoded.push(byte as char),
            _ => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    encoded
}

fn percent_decode_path(path: &str) -> Result<String, String> {
    let bytes = path.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            if index + 2 >= bytes.len() {
                return Err(String::from("truncated percent escape in request path"));
            }
            let hex = std::str::from_utf8(&bytes[index + 1..index + 3])
                .map_err(|error| format!("invalid percent escape in request path: {error}"))?;
            let value = u8::from_str_radix(hex, 16)
                .map_err(|error| format!("invalid percent escape in request path: {error}"))?;
            decoded.push(value);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).map_err(|error| format!("request path is not valid UTF-8: {error}"))
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String), String> {
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .map_err(|error| format!("failed to set HTTP read timeout: {error}"))?;
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            break position + 4;
        }
        if buffer.len() > 64 * 1024 {
            return Err(String::from("HTTP request headers exceed 64 KiB"));
        }
        let read = stream
            .read(&mut chunk)
            .map_err(|error| format!("failed to read HTTP request: {error}"))?;
        if read == 0 {
            return Err(String::from(
                "connection closed before HTTP headers completed",
            ));
        }
        buffer.extend_from_slice(&chunk[..read]);
    };

    let header_text = std::str::from_utf8(&buffer[..header_end - 4])
        .map_err(|error| format!("HTTP request headers are not UTF-8: {error}"))?;
    let mut lines = header_text.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| String::from("HTTP request has no request line"))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| String::from("HTTP request line has no method"))?
        .to_owned();
    let target = parts
        .next()
        .ok_or_else(|| String::from("HTTP request line has no target"))?
        .to_owned();
    Ok((method, target))
}

fn handle_cts_connection(mut stream: TcpStream, cts_root: &Path) -> Result<(), String> {
    let (method, target) = read_http_request(&mut stream)?;
    let path = target.split('?').next().unwrap_or(&target);

    if method != "GET" && method != "HEAD" {
        return write_http_response(
            &mut stream,
            405,
            "Method Not Allowed",
            "text/plain",
            b"Method Not Allowed",
        );
    }

    if path == "/runner.html" || path == "/" {
        return write_http_response(
            &mut stream,
            200,
            "OK",
            "text/html; charset=utf-8",
            CTS_RUNNER_HTML.as_bytes(),
        );
    }

    let decoded = percent_decode_path(path)?;
    let relative = decoded.trim_start_matches('/');
    let relative_path = Path::new(relative);
    if relative_path.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return write_http_response(
            &mut stream,
            400,
            "Bad Request",
            "text/plain",
            b"Bad Request",
        );
    }

    let canonical_root = fs::canonicalize(cts_root)
        .map_err(|error| format!("failed to resolve CTS root {}: {error}", cts_root.display()))?;
    let candidate = canonical_root.join(relative_path);
    let Ok(canonical_candidate) = fs::canonicalize(&candidate) else {
        return write_http_response(&mut stream, 404, "Not Found", "text/plain", b"Not Found");
    };
    if !canonical_candidate.starts_with(&canonical_root) {
        return write_http_response(&mut stream, 403, "Forbidden", "text/plain", b"Forbidden");
    }
    if canonical_candidate.is_dir() {
        return write_http_response(&mut stream, 404, "Not Found", "text/plain", b"Not Found");
    }

    let contents = match fs::read(&canonical_candidate) {
        Ok(contents) => contents,
        Err(error) => {
            return write_http_response(
                &mut stream,
                404,
                "Not Found",
                "text/plain",
                format!("Not Found: {error}").as_bytes(),
            );
        }
    };
    let content_type = content_type_for_path(&canonical_candidate);
    write_http_response(&mut stream, 200, "OK", content_type, &contents)
}

fn content_type_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "json" | "map" => "application/json",
        "wasm" => "application/wasm",
        "css" => "text/css; charset=utf-8",
        "txt" => "text/plain; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        "ico" => "image/x-icon",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        _ => "application/octet-stream",
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(), String> {
    let headers = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(headers.as_bytes())
        .and_then(|_| stream.write_all(body))
        .and_then(|_| stream.flush())
        .map_err(|error| format!("failed to write HTTP response: {error}"))
}

struct CtsOutcome {
    status: String,
    counts: BTreeMap<String, usize>,
    errors: Vec<String>,
    stopped_early: bool,
}

pub fn run_cts(args: CtsArgs) -> Result<(), String> {
    let query = args
        .query
        .clone()
        .unwrap_or_else(|| String::from("webgpu:*"));
    let repo_root = repo_root();
    let cts_root = match args.cts_root.clone() {
        Some(path) => path,
        None => repo_root.join(DEFAULT_CTS_ROOT),
    };
    let cts_root = fs::canonicalize(&cts_root).map_err(|error| {
        format!(
            "failed to resolve WebGPU CTS root {}: {error} (check out the CTS there or pass --cts-root)",
            cts_root.display()
        )
    })?;
    if !cts_root.join("out/webgpu/listing.js").is_file() {
        return Err(format!(
            "{} does not contain a built WebGPU CTS (`out/webgpu/listing.js` is missing); run `npm ci && npm run standalone` in the CTS checkout",
            cts_root.display()
        ));
    }

    let output_path = match args.output.clone() {
        Some(path) => path,
        None => temp_dir_path("cts-results").join("results.jsonl"),
    };
    let server = CtsServer::start(cts_root, output_path.clone())?;
    let runner_url = server.runner_url(&query, &args);

    let browser_build = if args.debug_build {
        RunnerBuildProfile::Debug
    } else {
        RunnerBuildProfile::Release
    };
    let executable = ensure_browser_executable(browser_build)?;
    let browser_port = pick_unused_port()?;
    let mut browser = BrowserProcess::start(
        &executable,
        browser_port,
        Some("about:blank"),
        !args.headed,
        false,
    )?;
    let session = WebDriverSession::create(browser.port)?;

    println!("CT controller: http://127.0.0.1:{}", server.port);
    println!("CTS root: {}", server.cts_root.display());
    println!("Query: {query}");
    println!("Results: {}", output_path.display());

    let started = Instant::now();
    let navigate_result = session.navigate(&runner_url);
    let outcome = match navigate_result {
        Err(error) => Err(format!("failed to navigate browser to CTS runner: {error}")),
        Ok(()) => wait_for_cts_completion(&server, &session, &mut browser, &args, started),
    };

    let delete_result = session.delete();
    let browser_shutdown = browser.wait_for_exit(Duration::from_secs(10));
    if let Err(error) = delete_result {
        error!("[cts-runner] failed to delete WebDriver session: {error}");
    }
    if let Err(error) = &browser_shutdown {
        error!("[cts-runner] failed to shut down browser: {error}");
    }

    let result_count = server
        .state
        .lock()
        .map(|state| state.result_count)
        .unwrap_or(0);
    let outcome = outcome?;
    for error in &outcome.errors {
        error!("[cts-runner] {error}");
    }
    print_cts_summary(&output_path, result_count, &outcome)?;

    let failures: Vec<String> = outcome
        .counts
        .iter()
        .filter(|(status, count)| {
            **count > 0 && status.as_str() != "pass" && status.as_str() != "skip"
        })
        .map(|(status, count)| format!("{status}={count}"))
        .collect();
    if !failures.is_empty() || outcome.status != "finished" || !outcome.errors.is_empty() {
        return Err(format!(
            "WebGPU CTS run failed: status={} counts={:?} errors={} (see {})",
            outcome.status,
            outcome.counts,
            outcome.errors.len(),
            output_path.display()
        ));
    }
    if outcome.stopped_early {
        println!("Stopped early after first failure (--failfast).");
    }
    Ok(())
}

fn wait_for_cts_completion(
    server: &CtsServer,
    session: &WebDriverSession,
    browser: &mut BrowserProcess,
    args: &CtsArgs,
    started: Instant,
) -> Result<CtsOutcome, String> {
    let mut last_progress = Instant::now();
    let mut reported_count = 0usize;
    let mut latest_status = String::from("missing");
    let mut latest_counts = BTreeMap::new();
    let mut latest_errors = Vec::new();
    loop {
        if let Some(status) = browser
            .child
            .try_wait()
            .map_err(|error| format!("failed to poll browser process: {error}"))?
        {
            let stderr = super::read_child_stderr(&mut browser.child);
            return Err(format!(
                "browser exited before CTS completed (status {status}): {stderr}"
            ));
        }

        let polled = session.execute_script(
            r#"return (function () {
                var cts = window.__cts;
                if (!cts) {
                    return { missing: true };
                }
                var results = cts.results.splice(0, cts.results.length);
                return {
                    status: cts.status,
                    done: cts.done,
                    counts: cts.counts,
                    errors: cts.errors.slice(),
                    results: results,
                    current: cts.current,
                    stoppedEarly: cts.stoppedEarly === true
                };
            }());"#,
            &[],
        )?;
        if polled.get("missing").and_then(Value::as_bool) == Some(true) {
            if args.timeout_ms > 0 && started.elapsed() >= Duration::from_millis(args.timeout_ms) {
                return Err(format!(
                    "WebGPU CTS runner page did not start within {}ms",
                    args.timeout_ms
                ));
            }
            thread::sleep(CTS_POLL_INTERVAL);
            continue;
        }

        if let Some(results) = polled.get("results").and_then(Value::as_array) {
            let mut state = server
                .state
                .lock()
                .map_err(|_| String::from("CTS result writer lock poisoned"))?;
            for result in results {
                let line = serde_json::to_string(result)
                    .map_err(|error| format!("failed to serialize CTS result record: {error}"))?;
                state.write_result(&line)?;
            }
        }
        if let Some(status) = polled.get("status").and_then(Value::as_str) {
            latest_status = status.to_owned();
        }
        if let Some(counts) = polled.get("counts").and_then(Value::as_object) {
            latest_counts = counts
                .iter()
                .filter_map(|(status, count)| {
                    count.as_u64().map(|count| (status.clone(), count as usize))
                })
                .collect();
        }
        if let Some(errors) = polled.get("errors").and_then(Value::as_array) {
            latest_errors = errors
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
        }

        let result_count = server
            .state
            .lock()
            .map(|state| state.result_count)
            .unwrap_or(0);
        if result_count != reported_count && last_progress.elapsed() >= CTS_PROGRESS_INTERVAL {
            reported_count = result_count;
            last_progress = Instant::now();
            let current = polled
                .get("current")
                .and_then(Value::as_str)
                .unwrap_or("<none>");
            println!(
                "CTS progress: results={result_count} elapsed={:.1}s current={current}",
                started.elapsed().as_secs_f64()
            );
        }

        if latest_status == "finished" || latest_status == "failed" {
            println!(
                "CTS completed: status={latest_status} results={result_count} elapsed={:.1}s",
                started.elapsed().as_secs_f64()
            );
            return Ok(CtsOutcome {
                status: latest_status.clone(),
                counts: latest_counts,
                errors: latest_errors,
                stopped_early: polled
                    .get("stoppedEarly")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            });
        }

        if args.timeout_ms > 0 && started.elapsed() >= Duration::from_millis(args.timeout_ms) {
            return Err(format!(
                "WebGPU CTS run timed out after {}ms with {result_count} results",
                args.timeout_ms
            ));
        }

        thread::sleep(CTS_POLL_INTERVAL);
    }
}

fn print_cts_summary(
    output_path: &Path,
    result_count: usize,
    outcome: &CtsOutcome,
) -> Result<(), String> {
    let file = File::open(output_path)
        .map_err(|error| format!("failed to open {}: {error}", output_path.display()))?;
    let reader = BufReader::new(file);
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|error| format!("failed to read result line: {error}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let record: Value = serde_json::from_str(&line)
            .map_err(|error| format!("failed to parse result line: {error}"))?;
        let status = record
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        *counts.entry(status.clone()).or_default() += 1;
        if status != "pass" && status != "skip" {
            let name = record
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("<unknown>");
            let logs: Vec<String> = record
                .get("logs")
                .and_then(Value::as_array)
                .map(|entries| {
                    entries
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let first_log = logs.first().cloned().unwrap_or_default();
            failures.push(format!("  {status} {name}\n    {first_log}"));
        }
    }
    println!("Summary ({result_count} results):");
    for (status, count) in &counts {
        println!("  {status}: {count}");
    }
    if outcome.status != "finished" {
        println!("Runner status: {}", outcome.status);
    }
    if !failures.is_empty() {
        let max_print = 200usize;
        println!("Failures (first {max_print} of {}):", failures.len());
        for failure in failures.iter().take(max_print) {
            println!("{failure}");
        }
        if failures.len() > max_print {
            println!(
                "  ... {} more failures in {}",
                failures.len() - max_print,
                output_path.display()
            );
        }
    }
    Ok(())
}
