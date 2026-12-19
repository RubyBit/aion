# aion-engine-sys

Raw FFI bindings to [aion](https://github.com/RubyBit/aion)'s C ABI (`include/aion.h`).
The build compiles aion from the Zig sources in this package and links it statically.
For a safe API use `aion-engine`.

## Requirements

Zig, at exactly the version in `build.zig.zon` (`.minimum_zig_version`), on `PATH`
or named by `AION_ENGINE_ZIG`. The build checks the version and says which one it
needs.

## Choices

An application makes these once, in its `.cargo/config.toml`:

```toml
[env]
AION_ENGINE_CPU = "portable"  # or "native"
```

| variable | values | default |
|---|---|---|
| `AION_ENGINE_CPU` | `portable`: kernels for every CPU of the target, picked at runtime. `native`: only for the machine running the build | `portable` |
| `AION_ENGINE_ZIG` | path to zig | `zig` |

These are environment variables, not Cargo features, because Cargo merges
features across a dependency graph and these are the final application's
decisions.

## GPU

The `gpu` feature builds the WebGPU backend and links wgpu-native, the prebuilt
version pinned in `build.zig.zon`, as an ordinary shared library:
`libwgpu_native.so`, `libwgpu_native.dylib` or `wgpu_native.dll`. Code using the
bindings calls `aion_gpu_use_linked()` once before asking for a GPU (`aion-engine`
does this itself). `aion_gpu_adapters` then lists the GPUs aion can use.

`cargo run` and `cargo test` find the library on their own. An application that
ships puts it next to its executable and adds an rpath (`@executable_path` on
macOS, `$ORIGIN` on Linux); on Windows the DLL next to the `.exe` is enough. The
application's build script finds the library in the folder `DEP_AION_ROOT`.

wgpu-native is not linked statically: its static library is a Rust staticlib
carrying its own copy of Rust's std, which collides with the application's.

In Docker on Linux, wgpu reaches an NVIDIA GPU through Vulkan, which needs the
graphics driver capability in the container (`NVIDIA_DRIVER_CAPABILITIES`
including `graphics`). Without it there are no adapters.

## Targets

| target | CPU | GPU |
|---|---|---|
| `aarch64-apple-darwin`, `x86_64-apple-darwin` | yes | yes (Metal) |
| `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu` (glibc 2.28+) | yes | yes (Vulkan, GL) |
| `x86_64-pc-windows-msvc` | yes | yes (D3D12, Vulkan) |
| `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl` | yes, untested | no |
| `aarch64-pc-windows-msvc` | yes, untested | no |

## Bindings

`src/bindings.rs` is bindgen's output, checked in, so building needs no libclang.
`cargo test --test bindings` fails when it no longer matches `include/aion.h`;
`AION_ENGINE_BLESS=1 cargo test --test bindings` regenerates it.
