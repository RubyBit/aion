// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! The checked-in bindings match what bindgen makes of `include/aion.h` now.
//! `AION_ENGINE_BLESS=1 cargo test --test bindings` rewrites them instead.
//!
//! Not on Windows: there clang gives C enums the type `int` rather than
//! `unsigned int`, which changes the text of the bindings but not the ABI.

#![cfg(not(windows))]

use std::path::Path;

#[test]
fn bindings_match_header() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let include = root.join("include");
    let generated = bindgen::Builder::default()
        .header(include.join("aion.h").to_str().unwrap())
        .clang_arg(format!("-I{}", include.display()))
        .allowlist_function("aion_.*")
        .allowlist_type("Aion.*")
        .allowlist_var("AION_.*")
        // A C enum can hold any value; a Rust enum holding an unlisted one is
        // undefined behaviour. Newtypes with associated constants are always safe.
        .default_enum_style(bindgen::EnumVariation::NewType { is_bitfield: false, is_global: false })
        .prepend_enum_name(false)
        .use_core()
        .rust_target(bindgen::RustTarget::stable(85, 0).unwrap()) // = rust-version
        .rust_edition(bindgen::RustEdition::Edition2024)
        .formatter(bindgen::Formatter::Prettyplease)
        .generate()
        .expect("bindgen")
        .to_string();

    let path = root.join("bindings/rust/aion-engine-sys/src/bindings.rs");
    if std::env::var_os("AION_ENGINE_BLESS").is_some() {
        std::fs::write(&path, &generated).unwrap();
        return;
    }
    let checked_in = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        checked_in == generated,
        "{} is out of date with include/aion.h: run `AION_ENGINE_BLESS=1 cargo test --test bindings`",
        path.display()
    );
}
