// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Gets aion's static library, by downloading this version's prebuilt archive or
//! by building it from the Zig sources in this package, and links it. With the
//! `gpu` feature it also links wgpu-native as an ordinary shared library, which the
//! application ships beside its executable. (Not statically: wgpu-native's static
//! library is a Rust staticlib with its own copy of std, which collides with the
//! application's.)
//!
//! An application decides once, in its `.cargo/config.toml` `[env]` table:
//!
//!   AION_ENGINE_SOURCE       = "download" (default) | "build"
//!   AION_ENGINE_DOWNLOAD_URL = the folder holding the archives (default: this
//!                              version's GitHub release), for a mirror
//!   AION_ENGINE_CPU          = "portable" (default) | "native"   CPU kernels: every CPU
//!                              of the target, or only this machine's (build only)
//!   AION_ENGINE_ZIG          = path to zig (default: `zig` on PATH; build only)
//!
//! A download is checked against the SHA-256 in `checksums.sha256`, written into
//! the package when it is published, so the archive is the one built for it. A
//! build needs the exact zig in build.zig.zon's `.minimum_zig_version`.
//! Everything goes under OUT_DIR, never into the sources.

use std::env;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Where `download` finds a version's archives by default.
const RELEASES: &str = "https://github.com/RubyBit/aion/releases/download";

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let gpu = env::var_os("CARGO_FEATURE_GPU").is_some();

    for path in ["src", "include", "build.zig", "build.zig.zon", CHECKSUMS] {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }
    for var in [
        "AION_ENGINE_SOURCE",
        "AION_ENGINE_DOWNLOAD_URL",
        "AION_ENGINE_ZIG",
        "AION_ENGINE_CPU",
        "MACOSX_DEPLOYMENT_TARGET",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let zig_target = zig_target(&target, gpu);
    let prefix = out.join("aion");
    match choice("AION_ENGINE_SOURCE", &["download", "build"]) {
        "download" => download(&root, &target, &prefix),
        _ => build(&root, &out, &target, &zig_target, gpu, &prefix),
    }

    println!("cargo:rustc-link-search=native={}", prefix.join("lib").display());
    println!("cargo:rustc-link-lib=static=aion");
    // For an application's own build script, as DEP_AION_ROOT: the folder holding,
    // with `gpu`, the wgpu-native shared library to ship.
    println!("cargo:root={}", prefix.display());

    if gpu {
        // `cargo run` and `cargo test` put this folder on the library path.
        println!("cargo:rustc-link-search=native={}", prefix.display());
        println!("cargo:rustc-link-lib=dylib=wgpu_native");
    }
}

/// The package's file of `sha256  archive` lines, one per prebuilt archive.
const CHECKSUMS: &str = "bindings/rust/aion-engine-sys/checksums.sha256";

/// The archive `download` fetches for `target`, and the publish workflow uploads.
fn archive_name(target: &str) -> String {
    format!("aion-engine-sys-{}-{target}.tar.gz", env::var("CARGO_PKG_VERSION").unwrap())
}

/// Fetch this version's prebuilt archive for `target`, check it, and unpack it
/// into `prefix`. The archive holds what `build` installs, built in the same way
/// (portable CPU kernels, the GPU backend wherever wgpu-native exists), so it
/// serves builds with `gpu` and without.
fn download(root: &Path, target: &str, prefix: &Path) {
    if env::var("AION_ENGINE_CPU").is_ok_and(|v| v != "portable") {
        panic!("AION_ENGINE_CPU=native compiles aion for this machine: set AION_ENGINE_SOURCE=build");
    }
    let name = archive_name(target);
    let sums = std::fs::read_to_string(root.join(CHECKSUMS)).unwrap_or_default();
    let want = sums
        .lines()
        .filter(|l| !l.starts_with('#'))
        .find_map(|l| l.split_once("  ").filter(|(_, file)| file.trim() == name).map(|(sum, _)| sum.trim()))
        .unwrap_or_else(|| {
            panic!(
                "this aion-engine-sys has no prebuilt archive for {target} ({CHECKSUMS} lists none named {name}). \
                 Set AION_ENGINE_SOURCE=build to build aion from source with zig."
            )
        });

    let base = env::var("AION_ENGINE_DOWNLOAD_URL")
        .unwrap_or_else(|_| format!("{RELEASES}/v{}", env::var("CARGO_PKG_VERSION").unwrap()));
    let url = format!("{}/{name}", base.trim_end_matches('/'));
    let mut bytes = Vec::new();
    ureq::get(&url)
        .call()
        .unwrap_or_else(|e| panic!("cannot download {url}: {e}"))
        .into_body()
        .into_reader()
        .read_to_end(&mut bytes)
        .unwrap_or_else(|e| panic!("cannot download {url}: {e}"));

    use sha2::Digest;
    let got = format!("{:x}", sha2::Sha256::digest(&bytes));
    if got != want {
        panic!("{url} has SHA-256 {got}, not the {want} this aion-engine-sys was published with");
    }
    if prefix.exists() {
        std::fs::remove_dir_all(prefix).unwrap();
    }
    tar::Archive::new(flate2::read::GzDecoder::new(&bytes[..]))
        .unpack(prefix)
        .unwrap_or_else(|e| panic!("cannot unpack {url}: {e}"));
}

/// Build aion from the Zig sources in this package into `prefix`.
fn build(root: &Path, out: &Path, target: &str, zig_target: &str, gpu: bool, prefix: &Path) {
    let zig = env::var("AION_ENGINE_ZIG").unwrap_or_else(|_| "zig".into());
    check_zig_version(&zig, root);

    let portable = choice("AION_ENGINE_CPU", &["portable", "native"]) == "portable";
    if !portable && target != env::var("HOST").unwrap() {
        panic!("AION_ENGINE_CPU=native builds for the machine running the build, but the target is {target}");
    }

    let mut cmd = Command::new(&zig);
    cmd.current_dir(root)
        .args(["build", "install"])
        .args(gpu.then_some("wgpu-runtime"))
        .arg("-Doptimize=ReleaseFast")
        .arg("-Dlinkage=static")
        .arg(format!("-Dtarget={zig_target}"))
        .arg(format!("-Dgpu={gpu}"))
        .arg(format!("-Dmultiversion={portable}"))
        .arg(if portable { "-Dcpu=baseline" } else { "-Dcpu=native" })
        .args((!target.contains("windows")).then_some("-Dpic=true"))
        .arg("--prefix")
        .arg(prefix)
        .arg("--cache-dir")
        .arg(out.join("zig-cache"))
        .env("ZIG_LOCAL_PKG_DIR", out.join("zig-pkg"));
    run(cmd);
}

/// The value of `var`: the first of `allowed` when unset, an error when not one of them.
fn choice(var: &str, allowed: &[&'static str]) -> &'static str {
    match env::var(var) {
        Err(_) => allowed[0],
        Ok(value) => allowed
            .iter()
            .copied()
            .find(|a| *a == value)
            .unwrap_or_else(|| panic!("{var}={value:?}: expected one of {allowed:?}")),
    }
}

fn check_zig_version(zig: &str, root: &Path) {
    let zon = std::fs::read_to_string(root.join("build.zig.zon")).unwrap();
    let wanted = zon
        .lines()
        .find_map(|l| l.trim().strip_prefix(".minimum_zig_version = \""))
        .and_then(|rest| rest.split('"').next())
        .expect("build.zig.zon has no .minimum_zig_version");
    let output = Command::new(zig).arg("version").output().unwrap_or_else(|e| {
        panic!(
            "aion-engine-sys builds aion from source with zig {wanted}, but `{zig}` cannot run ({e}). \
             Install that zig and put it on PATH, or set AION_ENGINE_ZIG to it."
        )
    });
    let found = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if found != wanted {
        panic!("aion-engine-sys needs zig {wanted}, but `{zig}` is {found}. Set AION_ENGINE_ZIG to zig {wanted}.");
    }
}

/// The Zig target for a Rust one. Linux builds target glibc 2.28, like the wheels.
fn zig_target(target: &str, gpu: bool) -> String {
    let arch = target.split('-').next().unwrap();
    let (zig, has_wgpu) = match target {
        "aarch64-apple-darwin" | "x86_64-apple-darwin" => {
            let min = env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "11.0".into());
            (format!("{arch}-macos.{min}"), true)
        }
        "x86_64-unknown-linux-gnu" | "aarch64-unknown-linux-gnu" => (format!("{arch}-linux-gnu.2.28"), true),
        "x86_64-unknown-linux-musl" | "aarch64-unknown-linux-musl" => (format!("{arch}-linux-musl"), false),
        "x86_64-pc-windows-msvc" => ("x86_64-windows-msvc".into(), true),
        "aarch64-pc-windows-msvc" => ("aarch64-windows-msvc".into(), false),
        _ => panic!("aion-engine-sys does not support the target {target}"),
    };
    if gpu && !has_wgpu {
        panic!("the `gpu` feature needs a wgpu-native build for {target}, and there is none: build without it");
    }
    zig
}

fn run(mut cmd: Command) {
    let output = cmd.output().unwrap_or_else(|e| panic!("cannot run {cmd:?}: {e}"));
    if !output.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&output.stdout));
        eprintln!("{}", String::from_utf8_lossy(&output.stderr));
        panic!("zig build failed ({}): {cmd:?}", output.status);
    }
}
