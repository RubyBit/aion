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
AION_ENGINE_WGPU = "static"    # or "dynamic"; only with the `gpu` feature
AION_ENGINE_CPU  = "portable"  # or "native"
```

| variable | values | default |
|---|---|---|
| `AION_ENGINE_WGPU` | `static`: wgpu-native is linked into the binary. `dynamic`: an ordinary dynamic link against `libwgpu_native.{so,dylib}` / `wgpu_native.dll`, which the application ships | `static` |
| `AION_ENGINE_CPU` | `portable`: kernels for every CPU of the target, picked at runtime. `native`: only for the machine running the build | `portable` |
| `AION_ENGINE_ZIG` | path to zig | `zig` |

These are environment variables, not Cargo features, because Cargo merges
features across a dependency graph and how wgpu is linked is the final
application's decision.

## GPU

The `gpu` feature builds the WebGPU backend and links wgpu-native, from the
prebuilt version pinned in `build.zig.zon`. Code using the bindings calls
`aion_gpu_use_linked()` once before asking for a GPU (`aion-engine` does this
itself). `aion_gpu_adapters` then lists the GPUs aion can use.

With `AION_ENGINE_WGPU = "dynamic"`, `cargo run` and `cargo test` find the library
on their own. An application that ships puts the library next to its executable
and adds an rpath (`@executable_path` on macOS, `$ORIGIN` on Linux); on Windows
the DLL next to the `.exe` is enough. The application's build script finds the
library in `DEP_AION_WGPU_DIR`.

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
