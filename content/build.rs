//! Content crate build script.
//!
//! Sets an engine-specific cfg flag based on the active Cargo feature.
//! The engine features are mutually exclusive.

fn main() {
    let has_boa = std::env::var("CARGO_FEATURE_BOA").is_ok();
    let has_v8 = std::env::var("CARGO_FEATURE_V8").is_ok();
    let has_wasm = std::env::var("CARGO_FEATURE_WASM").is_ok();
    let enabled_backend_count = [has_boa, has_v8]
        .into_iter()
        .filter(|enabled| *enabled)
        .count();

    if enabled_backend_count != 1 {
        panic!("exactly one of `boa` or `v8` must be enabled");
    }

    if has_boa {
        println!("cargo:rustc-cfg=boa_backend");
    } else {
        let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
        let has_supported_arch = matches!(target_arch.as_str(), "x86_64" | "aarch64");
        let has_supported_platform = matches!(
            (target_os.as_str(), target_env.as_str()),
            ("macos", _) | ("linux", "gnu") | ("windows", "msvc")
        );
        if !has_supported_arch || !has_supported_platform {
            panic!(
                "v8 backend supports x86_64 and aarch64 on macOS, Linux (gnu) and Windows (msvc); selected target is {target_arch}-{target_os}-{target_env}"
            );
        }
        if has_wasm {
            panic!("features `v8` and `wasm` cannot be enabled together");
        }
        println!("cargo:rustc-cfg=v8_backend");
    }

    // Rerun if the active feature changes.
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_BOA");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_V8");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_WASM");
}
