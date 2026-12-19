// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Builds aion from the Zig sources in this package and links it. With the `gpu`
//! feature it also links wgpu-native, statically or as a shared library.
//!
//! An application decides once, in its `.cargo/config.toml` `[env]` table:
//!
//!   AION_ENGINE_WGPU = "static" (default) | "dynamic"    how wgpu-native is linked (`gpu`)
//!   AION_ENGINE_CPU  = "portable" (default) | "native"   CPU kernels: every CPU of the
//!                                                        target, or only this machine's
//!   AION_ENGINE_ZIG  = path to zig (default: `zig` on PATH)
//!
//! The zig must be the exact version in build.zig.zon's `.minimum_zig_version`.
//! Everything the build writes goes under OUT_DIR, never into the sources.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let gpu = env::var_os("CARGO_FEATURE_GPU").is_some();

    for path in ["src", "include", "build.zig", "build.zig.zon"] {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }
    for var in ["AION_ENGINE_ZIG", "AION_ENGINE_CPU", "AION_ENGINE_WGPU", "MACOSX_DEPLOYMENT_TARGET"] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let zig = env::var("AION_ENGINE_ZIG").unwrap_or_else(|_| "zig".into());
    check_zig_version(&zig, &root);

    let zig_target = zig_target(&target, gpu);
    let portable = choice("AION_ENGINE_CPU", &["portable", "native"]) == "portable";
    if !portable && target != env::var("HOST").unwrap() {
        panic!("AION_ENGINE_CPU=native builds for the machine running the build, but the target is {target}");
    }
    let wgpu = if gpu { Some(choice("AION_ENGINE_WGPU", &["static", "dynamic"])) } else { None };

    let prefix = out.join("aion");
    let mut cmd = Command::new(&zig);
    cmd.current_dir(&root)
        .args(["build", "install"])
        .args(gpu.then_some("wgpu-link"))
        .arg("-Doptimize=ReleaseFast")
        .arg("-Dlinkage=static")
        .arg(format!("-Dtarget={zig_target}"))
        .arg(format!("-Dgpu={gpu}"))
        .arg(format!("-Dmultiversion={portable}"))
        .arg(if portable { "-Dcpu=baseline" } else { "-Dcpu=native" })
        .args((!target.contains("windows")).then_some("-Dpic=true"))
        .arg("--prefix")
        .arg(&prefix)
        .arg("--cache-dir")
        .arg(out.join("zig-cache"))
        .env("ZIG_LOCAL_PKG_DIR", out.join("zig-pkg"));
    run(cmd);

    println!("cargo:rustc-link-search=native={}", prefix.join("lib").display());
    println!("cargo:rustc-link-lib=static=aion");
    // For an application's own build script (as DEP_AION_ROOT, DEP_AION_WGPU_DIR):
    // where the headers and, with `gpu`, the wgpu-native libraries to ship are.
    println!("cargo:root={}", prefix.display());

    if let Some(mode) = wgpu {
        let dir = prefix.join("wgpu").join(mode);
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:wgpu_dir={}", dir.display());
        if mode == "static" {
            println!("cargo:rustc-link-lib=static=wgpu_native");
            for lib in wgpu_system_libs(&target) {
                println!("cargo:rustc-link-lib={lib}");
            }
        } else {
            println!("cargo:rustc-link-lib=dylib=wgpu_native");
        }
    }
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

/// What a static wgpu-native needs from the system, beyond what Rust's std links.
fn wgpu_system_libs(target: &str) -> &'static [&'static str] {
    if target.contains("apple") {
        &[
            "framework=Metal",
            "framework=QuartzCore",
            "framework=CoreFoundation",
            "framework=Foundation",
            "framework=IOSurface",
            "framework=CoreGraphics",
            "dylib=objc",
        ]
    } else if target.contains("windows") {
        &[
            "dylib=d3d12",
            "dylib=dxgi",
            "dylib=d3dcompiler",
            "dylib=opengl32",
            "dylib=user32",
            "dylib=gdi32",
            "dylib=ole32",
            "dylib=oleaut32",
            "dylib=advapi32",
            "dylib=ws2_32",
            "dylib=userenv",
            "dylib=bcrypt",
            "dylib=ntdll",
            "dylib=propsys",
            "dylib=runtimeobject",
        ]
    } else {
        // Vulkan and EGL are opened at runtime; dl, pthread and m come with std.
        &[]
    }
}

fn run(mut cmd: Command) {
    let output = cmd.output().unwrap_or_else(|e| panic!("cannot run {cmd:?}: {e}"));
    if !output.status.success() {
        eprintln!("{}", String::from_utf8_lossy(&output.stdout));
        eprintln!("{}", String::from_utf8_lossy(&output.stderr));
        panic!("zig build failed ({}): {cmd:?}", output.status);
    }
}
