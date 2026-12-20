#!/usr/bin/env bash
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
#
# Make the prebuilt archives `AION_ENGINE_SOURCE=download` fetches: for each Rust
# target given, build aion through this crate's own build script (so the archive
# holds exactly what a source build installs), with the GPU backend wherever
# wgpu-native exists, and pack it as aion-engine-sys-<version>-<target>.tar.gz.
#
#   bindings/rust/aion-engine-sys/tools/archive.sh OUT_DIR TARGET...
#
# Needs zig (the pinned version), cargo with each target's std installed, and jq.
set -euo pipefail

out=$(mkdir -p "$1" && cd "$1" && pwd)
shift
version=$(cargo metadata --no-deps --format-version 1 | jq -r '.packages[] | select(.name == "aion-engine-sys") | .version')

for target in "$@"; do
  case "$target" in
    *-linux-musl | aarch64-pc-windows-msvc) features=() ;; # no wgpu-native build
    *) features=(--features gpu) ;;
  esac
  dir=$(AION_ENGINE_SOURCE=build AION_ENGINE_CPU=portable \
    cargo build --release --lib -p aion-engine-sys --target "$target" ${features[@]+"${features[@]}"} --message-format json |
    jq -r 'select(.reason == "build-script-executed" and (.package_id | contains("aion-engine-sys"))) | .out_dir')
  name="aion-engine-sys-$version-$target.tar.gz"
  tar -czf "$out/$name" -C "$dir/aion" .
  echo "$name"
done
