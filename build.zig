// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

const std = @import("std");
const tier_kinds = @import("src/aion/backend/cpu/multiversion/tier_kinds.zig");

// Although this function looks imperative, it does not perform the build
// directly and instead it mutates the build graph (`b`) that will be then
// executed by an external runner. The functions in `std.Build` implement a DSL
// for defining build steps and express dependencies between them, allowing the
// build runner to parallelize the build automatically (and the cache system to
// know when a step doesn't need to be re-run).
pub fn build(b: *std.Build) void {
    // Standard target options allow the person running `zig build` to choose
    // what target to build for. Here we do not override the defaults, which
    // means any target is allowed, and the default is native. Other options
    // for restricting supported target set are available.
    const target = b.standardTargetOptions(.{});

    // target.query.cpu_features_add.addFeature(@intFromEnum(std.Target.x86.Feature.avxvnni));
    // // add also avxvnniint8
    // target.query.cpu_features_add.addFeature(@intFromEnum(std.Target.x86.Feature.avxvnniint8));
    // // also add avxvnniint16
    // target.query.cpu_features_add.addFeature(@intFromEnum(std.Target.x86.Feature.avxvnniint16));

    // // Print default features
    // {
    //     // Re-resolve target to see updated features in result if query was modified
    //     const resolved_target = std.Build.resolveTargetQuery(b, target.query);
    //     const cpu = resolved_target.result.cpu;
    //     std.debug.print("Target: {s}-{s}-{s}\n", .{ @tagName(cpu.arch), @tagName(resolved_target.result.os.tag), cpu.model.name });
    //     std.debug.print("Features: ", .{});
    //     var first = true;

    //     switch (cpu.arch) {
    //         .x86_64 => {
    //             for (std.Target.x86.all_features, 0..) |feature, i| {
    //                 if (cpu.features.isEnabled(@intCast(i))) {
    //                     if (!first) std.debug.print(", ", .{});
    //                     std.debug.print("{s}", .{feature.name});
    //                     first = false;
    //                 }
    //             }
    //         },
    //         else => std.debug.print("(unsupported architecture for feature listing)", .{}),
    //     }
    //     std.debug.print("\n", .{});
    // }

    // Standard optimization options allow the person running `zig build` to select
    // between Debug, ReleaseSafe, ReleaseFast, and ReleaseSmall. Here we do not
    // set a preferred release mode, allowing the user to decide how to optimize.
    const optimize = b.standardOptimizeOption(.{});
    // It's also possible to define more custom flags to toggle optional features
    // of this build script using `b.option()`. All defined flags (including
    // target and optimize options) will be listed when running `zig build --help`
    // in this directory.

    // Portable multi-ISA CPU kernels: when enabled (the default), the public
    // `aion` module and shipped library are compiled at the x86_64_v3 floor
    // (AVX2 + FMA) and carry per-ISA kernel objects (v3/v3_vnni/v4). Runtime
    // CPUID dispatch selects among them, and any Zig artifact that imports the
    // module links the tier objects transitively.
    // Pass `-Dmultiversion=false` for a plain native library (fast dev iteration).
    const multiversion: bool = b.option(
        bool,
        "multiversion",
        "Build portable multi-ISA CPU kernel objects with runtime dispatch (x86_64)",
    ) orelse true;

    const want_x86_multiversion: bool = multiversion and target.result.cpu.arch == .x86_64;
    // aarch64: NEON f32 is fixed 4-wide, so the non-registry kernels don't vary by
    // width — multiversioning here is purely the int8 path: baseline (f32 accumulate),
    // FEAT_DotProd (`sdot`), and FEAT_I8MM (`smmla` matrix-multiply).
    const want_arm_multiversion: bool = multiversion and target.result.cpu.arch == .aarch64;
    const want_multiversion: bool = want_x86_multiversion or want_arm_multiversion;

    // The aarch64 analogue of x86_64_v3: a defined ARCHITECTURE level rather than
    // the build machine's core. ARMv8.2-A is the modern floor — every Neoverse
    // (so every Graviton2+), every Apple Silicon part, and mainstream ARM phone
    // cores since ~2018. It is also the level FEAT_DotProd is defined at, which is
    // what lets the tiers below assume it.
    //
    // Built on `generic` and not on a vendor core: adding an architecture level on
    // top of a specific model makes LLVM's tuning worse (measured ~10% slower conv
    // than either alternative), while `generic` + a level is exactly the portable
    // "run anywhere at or above this line" contract x86_64_v3 gives.
    //
    // ARMv8.0-only parts (Cortex-A53/A57/A72, Raspberry Pi 4) fall below this floor
    // and need `-Dmultiversion=false`, the same deal x86 pre-Haswell gets.
    const arm_floor: std.Target.aarch64.Feature = .v8_2a;
    const armFloorQuery = struct {
        fn make(base: std.Target.Query, comptime extra: []const tier_kinds.Feature, floor: std.Target.aarch64.Feature) std.Target.Query {
            var q = base;
            // The architecture's generic model (LLVM "generic"; Zig 0.18 names it
            // `armv8a`), asked for by role so a rename cannot break the floor.
            q.cpu_model = .{ .explicit = std.Target.Cpu.Model.generic(.aarch64) };
            q.cpu_features_add = std.Target.Cpu.Feature.Set.empty;
            q.cpu_features_sub = std.Target.Cpu.Feature.Set.empty;
            q.cpu_features_add.addFeature(@intFromEnum(floor));
            inline for (extra) |f| q.cpu_features_add.addFeature(@intFromEnum(@field(std.Target.aarch64.Feature, @tagName(f))));
            return q;
        }
    }.make;

    // Portable-distribution floor for the main module. Only the registry kernels
    // (matmul/conv/quant) are dispatched to the tier objects; every non-registry
    // kernel (elementwise, activations, softmax, norms, RoPE, LSTM, the
    // simd.lanesF32 family) runs at the main module's ISA. The x86 multiversion
    // main module is therefore ALWAYS floored to x86_64_v3 (AVX2 + FMA): the
    // shipped artifact is a reproducible AVX2-class binary regardless of the build
    // machine's CPU, so a wheel built on an AVX-512 box never SIGILLs elsewhere.
    //
    // v3 (Haswell 2013 / AMD 2015+) is the modern portability floor. We do NOT
    // fall back to v2 (SSE-only, no FMA): v2 de-vectorizes the FMA-heavy
    // activation/norm kernels and regresses badly (~7x slower silero VAD), and a
    // genuine v2-only CPU is pre-2013 and out of support. The registry kernels
    // still dispatch up to v3_vnni / v4 (AVX-512/VNNI) via the tiers.
    //
    // aarch64 floors the same way, to `arm_floor` above; before that it floored
    // only on x86 and an aarch64 multiversion build compiled the main module for
    // the build machine's own core, which made the dispatch the only portable part.
    //
    // For a plain native build (no floor, no dispatch — fastest local iteration),
    // pass `-Dmultiversion=false`.
    const main_target: std.Build.ResolvedTarget = if (want_x86_multiversion) blk: {
        var q = target.query;
        q.cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 };
        q.cpu_features_add = std.Target.Cpu.Feature.Set.empty;
        q.cpu_features_sub = std.Target.Cpu.Feature.Set.empty;
        break :blk b.resolveTargetQuery(q);
    } else if (want_arm_multiversion)
        b.resolveTargetQuery(armFloorQuery(target.query, &.{}, arm_floor))
    else
        target;

    const linkage = b.option(
        std.builtin.LinkMode,
        "linkage",
        "Library linkage: .static (default) or .dynamic",
    ) orelse .static;

    // When statically linking Aion into a shared object (e.g. Python extension
    // modules on Linux), the static library objects must be position-independent.
    //
    // Enable with: `zig build install -Dpic=true`.
    const pic: bool = b.option(
        bool,
        "pic",
        "Build the library with position-independent code (useful for FFI)",
    ) orelse false;

    // Feature-gate the WebGPU GPU backend (Rust `#[cfg(feature)]` equivalent).
    // Default ON so a plain `zig build` (incl. zls's module-resolution runner)
    // compiles the in-tree gpu code; `-Dgpu=false` excludes it entirely (no wgpu
    // fetch/link). Drives `build_options.enable_gpu`, read by root.zig.
    const want_gpu = b.option(bool, "gpu", "Build the WebGPU (wgpu-native) backend (default true; -Dgpu=false to skip)") orelse true;
    // Resolve the prebuilt wgpu package up front. Null when disabled, on an
    // unsupported target, or on the lazy-fetch's first pass (build re-runs once
    // fetched). `enable_gpu` follows this so the in-tree gpu code is only enabled
    // once its `wgpu` import is actually wired - never half-configured.
    const wgpu_dep: ?WgpuDep = if (want_gpu) wgpuDependency(b, target) else null;
    const enable_gpu = wgpu_dep != null;

    // Target used to translate `wgpu.h`. MSVC's <stdint.h> uses non-standard
    // integer suffixes (e.g. `4294967295ui32`) that Zig's translate-c rejects, so
    // when building for -windows-msvc we translate against the GNU libc headers
    // instead. wgpu's public types are all fixed-width, so the generated bindings
    // are ABI-identical to what MSVC would produce; only the header parse differs.
    const wgpu_tc_target: std.Build.ResolvedTarget = blk: {
        const t = main_target.result;
        if (t.os.tag == .windows and t.abi == .msvc) {
            var q = main_target.query;
            q.abi = .gnu;
            break :blk b.resolveTargetQuery(q);
        }
        break :blk main_target;
    };

    // Expose a public Zig module for consumers (and our examples). With
    // multiversioning enabled this is the same portable-dispatch module shape as
    // the installed library: v3 floor on x86_64 plus transitive tier objects.
    // In a dependent package's build.zig:
    //   const aion_dep = b.dependency("aion", .{});
    //   exe.root_module.addImport("aion", aion_dep.module("aion"));
    // Off Windows every piece of aion links libc (see `lib_mod` below for why);
    // the module, its tier objects and the library must agree, or a program
    // linking libc meets tier objects that expect Zig's own startup symbols
    // (`__zig_elf_auxv`, `__zig_elf_static_tls`) and fails to link.
    const aion_mod = b.addModule("aion", .{
        .root_source_file = b.path("src/root.zig"),
        .target = main_target,
        .optimize = optimize,
        .link_libc = if (main_target.result.os.tag != .windows) true else null,
        .imports = &.{},
    });
    const aion_build_options = b.addOptions();
    aion_build_options.addOption(bool, "multiversion", want_multiversion);
    aion_build_options.addOption(bool, "enable_gpu", enable_gpu);
    aion_mod.addImport("build_options", aion_build_options.createModule());

    // When the GPU feature is on, the `aion` module carries the translate-c'd
    // `wgpu` bindings. A consumer references wgpu-native symbols only if it calls
    // `gpu.wgpu.useLinked()`, and then links wgpu-native itself (the in-tree GPU
    // test and bench do, see `WgpuDep.linkInto`); one that calls
    // `gpu.wgpu.load(path)` opens it at runtime instead (see
    // `backend/gpu/wgpu.zig`). `-Dgpu=false` keeps consumers fully CPU-only (the
    // `wgpu` import is never created).
    if (wgpu_dep) |wd| {
        const translate = b.addTranslateC(.{
            .root_source_file = wd.dep.path("include/webgpu/wgpu.h"),
            .target = wgpu_tc_target,
            .optimize = optimize,
        });
        translate.addIncludePath(wd.dep.path("include/webgpu"));
        aion_mod.addImport("wgpu", translate.createModule());
    }

    // Portable multiversioning: compile `kernels_export.zig` once per ISA tier.
    // Each object is built at its own CPU model/feature set, so its `@Vector`
    // kernels lower to that ISA (e.g. the v4 object emits real AVX-512). The
    // objects share no global symbols except their uniquely-named accessor, so the
    // per-tier kernel copies don't collide. Built once and attached to the public
    // module plus the shipped C/FFI library.
    var tier_objs: [4]*std.Build.Step.Compile = undefined;
    var n_tiers: usize = 0;

    // Builds one tier object from `tier_kernels_root.zig` at `tier_target`, with
    // the given lane width and quant encoding, and records it in `tier_objs`.
    const TierBuild = struct {
        fn add(
            bld: *std.Build,
            objs: *[4]*std.Build.Step.Compile,
            count: *usize,
            opt: std.builtin.OptimizeMode,
            want_pic: bool,
            name: []const u8,
            lanes: u32,
            quant: tier_kinds.QuantGemm,
            f32_gemm: tier_kinds.F32Gemm,
            tier_target: std.Build.ResolvedTarget,
        ) void {
            const tier_opts = bld.addOptions();
            tier_opts.addOption(u32, "lanes", lanes);
            tier_opts.addOption([]const u8, "tier_name", name);
            tier_opts.addOption(u8, "quant_enc", @intFromEnum(quant));
            tier_opts.addOption(u8, "f32_gemm", @intFromEnum(f32_gemm));

            const tier_mod = bld.createModule(.{
                .root_source_file = bld.path("src/tier_kernels_root.zig"),
                .target = tier_target,
                .optimize = opt,
                // Like every piece of aion off Windows (see `aion_mod`).
                .link_libc = if (tier_target.result.os.tag != .windows) true else null,
            });
            tier_mod.addOptions("tier_options", tier_opts);

            const tier_obj = bld.addObject(.{
                .name = bld.fmt("aion_kernels_{s}", .{name}),
                .root_module = tier_mod,
                // The VNNI tiers carry inline asm using the LLVM-only `{vex}`
                // encoding prefix, which the self-hosted x86 backend (the Debug
                // default on Linux) cannot assemble. Tier objects are release-perf
                // code anyway, so pin them to LLVM in every build mode.
                .use_llvm = true,
            });
            if (want_pic) tier_obj.root_module.pic = true;

            objs[count.*] = tier_obj;
            count.* += 1;
        }
    };

    // One object per tier in `tier_kinds`, compiled for exactly the features it
    // lists; dispatch selects it only when the CPU reports all of them.
    if (want_x86_multiversion) {
        inline for (tier_kinds.x86_tiers) |tier| {
            var q = target.query;
            q.cpu_model = .{ .explicit = &@field(std.Target.x86.cpu, tier.x86_model) };
            q.cpu_features_add = std.Target.Cpu.Feature.Set.empty;
            q.cpu_features_sub = std.Target.Cpu.Feature.Set.empty;
            inline for (tier.requires) |f| q.cpu_features_add.addFeature(@intFromEnum(@field(std.Target.x86.Feature, @tagName(f))));
            TierBuild.add(b, &tier_objs, &n_tiers, optimize, pic, tier.name, tier.lanes, tier.quant, tier.f32_gemm, b.resolveTargetQuery(q));
        }
    } else if (want_arm_multiversion) {
        // The floor is not just the main module's: the tiers carry the hot f32
        // matmul/conv kernels, and compiling those at plain ARMv8.0 instead cost
        // ~9% single-thread and ~16% at 10 threads on VGG-19.
        inline for (tier_kinds.arm_tiers) |tier| {
            const q = armFloorQuery(target.query, tier.requires, arm_floor);
            TierBuild.add(b, &tier_objs, &n_tiers, optimize, pic, tier.name, tier.lanes, tier.quant, tier.f32_gemm, b.resolveTargetQuery(q));
        }
    }

    // Zig 0.17's configuration serializer visits public named modules before
    // indexing compile steps. Referencing the emitted object as a LazyPath keeps
    // the same dependency while avoiding a serializer panic on `.addObject(o)`.
    for (tier_objs[0..n_tiers]) |o| aion_mod.addObjectFile(o.getEmittedBin());

    // Shipped library: main module floored to x86_64_v3, dispatch on, tier
    // objects linked. This is the artifact installed to `zig-out/lib`.
    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = main_target,
        .optimize = optimize,
    });
    {
        const bo = b.addOptions();
        bo.addOption(bool, "multiversion", want_multiversion);
        // The C-ABI library follows the GPU feature flag so C/FFI consumers can
        // create GPU devices when built with `-Dgpu`. The core object references
        // no wgpu symbols; see the `aion_wgpu_linked` member below.
        bo.addOption(bool, "enable_gpu", enable_gpu);
        lib_mod.addOptions("build_options", bo);
    }
    if (wgpu_dep) |wd| {
        const translate_lib = b.addTranslateC(.{
            .root_source_file = wd.dep.path("include/webgpu/wgpu.h"),
            .target = wgpu_tc_target,
            .optimize = optimize,
        });
        translate_lib.addIncludePath(wd.dep.path("include/webgpu"));
        const wgpu_c = translate_lib.createModule();
        lib_mod.addImport("wgpu", wgpu_c);

        // The archive's only member that references wgpu-native symbols, holding
        // `aion_gpu_use_linked` (see backend/gpu/wgpu_linked.zig). A linker pulls
        // it in only for a host that calls that function, so CPU-only hosts and
        // hosts that use `aion_gpu_load` link without wgpu-native.
        const linked_obj = b.addObject(.{
            .name = "aion_wgpu_linked",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/aion/backend/gpu/wgpu_linked.zig"),
                .target = main_target,
                .optimize = optimize,
                .pic = if (pic) true else null,
                .imports = &.{.{ .name = "wgpu", .module = wgpu_c }},
            }),
        });
        lib_mod.addObject(linked_obj);
    }

    // Foreign hosts (a Python process, a C program) use this library without
    // running Zig's startup code. Without libc, `std.Thread.spawn` on Linux
    // takes the raw-clone path that depends on startup-initialized TLS state
    // (`std.os.linux.tls.area_desc`) and crashes in any non-Zig host process.
    // Debug asserts, ReleaseFast segfaults. Link libc so thread creation goes
    // through pthread_create (and not raw syscall), FFI consumers final links always pull in libc
    // anyway. (Windows needs no libc here: threads go through kernel32, and
    // the MSVC-consumer link is configured separately below.)
    // Maybe changed in future zig versions? Need to potentially come back tot hsi in the future.
    if (target.result.os.tag != .windows) {
        lib_mod.link_libc = true;
    }

    const lib = b.addLibrary(.{
        .name = "aion",
        .root_module = lib_mod,
        .linkage = linkage,
    });

    // When a C/FFI consumer links the static library with its own toolchain
    // (e.g. Python extensions via setuptools: MSVC on Windows, the manylinux
    // GCC on Linux), the final link does not pull in Zig's builtins
    // (compiler-rt). MSVC has none of them, and old libgcc lacks some (e.g.
    // `__truncdfhf2`, f64->f16, only in libgcc >= 12). Bundle compiler-rt into
    // the archive so consumers don't need to know about extra runtime libraries.
    if (linkage == .static) {
        lib.bundle_compiler_rt = true;
    }

    if (pic) {
        lib_mod.pic = true;
    }

    for (tier_objs[0..n_tiers]) |o| lib_mod.addObject(o);

    b.installArtifact(lib);

    // Install public C header for FFI consumers.
    const install_header = b.addInstallFile(b.path("include/aion.h"), "include/aion.h");
    b.getInstallStep().dependOn(&install_header.step);
    // aion.h includes the vendored DLPack header (host memory crosses the ABI as a DLTensor).
    const install_dlpack = b.addInstallFile(b.path("include/dlpack/dlpack.h"), "include/dlpack/dlpack.h");
    b.getInstallStep().dependOn(&install_dlpack.step);

    // Nothing wgpu is bundled into the `aion` static library or its install
    // prefix. For hosts that open wgpu-native at runtime (`aion_gpu_load`; the
    // Python package ships it in the optional `aion-wgpu` package), this step
    // stages just that shared library into the prefix for packaging:
    //   zig build wgpu-runtime -Dtarget=<triple> --prefix <out>
    if (wgpu_dep) |wd| {
        const name = wd.runtimeLibName();
        const inst = b.addInstallFileWithDir(wd.dep.path(b.fmt("lib/{s}", .{name})), .prefix, name);
        const step = b.step("wgpu-runtime", "Stage the wgpu-native runtime library into the prefix (for the aion-wgpu package)");
        step.dependOn(&inst.step);
    }

    // For hosts that link wgpu-native and call `aion_gpu_use_linked` (the Rust
    // crate): the static library and the shared one, each in its own folder, so a
    // linker asked for one cannot take the other (ld64 prefers a .dylib beside a
    // .a). Every folder holds a file the linker finds as `wgpu_native`: on Windows
    // the DLL's import library is installed as `dynamic/wgpu_native.lib`.
    //   zig build wgpu-link -Dtarget=<triple> --prefix <out>
    //   -> <out>/wgpu/static/{libwgpu_native.a | wgpu_native.lib}
    //   -> <out>/wgpu/dynamic/{libwgpu_native.so | .dylib | wgpu_native.dll + wgpu_native.lib}
    if (wgpu_dep) |wd| {
        const step = b.step("wgpu-link", "Stage wgpu-native's static and shared libraries into the prefix (for hosts that link it)");
        const files: []const [2][]const u8 = if (wd.os == .windows) &.{
            .{ "wgpu_native.lib", "wgpu/static/wgpu_native.lib" },
            .{ "wgpu_native.dll", "wgpu/dynamic/wgpu_native.dll" },
            .{ "wgpu_native.dll.lib", "wgpu/dynamic/wgpu_native.lib" },
        } else &.{
            .{ "libwgpu_native.a", "wgpu/static/libwgpu_native.a" },
            .{ wd.runtimeLibName(), b.fmt("wgpu/dynamic/{s}", .{wd.runtimeLibName()}) },
        };
        for (files) |f| step.dependOn(&b.addInstallFileWithDir(wd.dep.path(b.fmt("lib/{s}", .{f[0]})), .prefix, f[1]).step);
    }

    // The archive the Rust crate downloads: aion's static library with wgpu-native's
    // merged in, one file per target. Only `aion_gpu_use_linked` reaches the wgpu
    // objects, so a host that never calls it links none of them; it pays the
    // download only. Dynamic wgpu needs the separate libraries of `wgpu-link`.
    //   zig build bundle -Dtarget=<triple> --prefix <out>
    //   -> <out>/bundle/{libaion.a | aion.lib}
    if (wgpu_dep) |wd| if (linkage == .static) {
        const merge = if (wd.os == .windows) b.addSystemCommand(&.{ b.graph.zig_exe, "lib" }) else b.addSystemCommand(&.{
            b.graph.zig_exe,
            "ar",
            if (wd.os == .macos) "--format=darwin" else "--format=gnu",
            "qcLs", // append the members of each input archive, then index them
        });
        const name = if (wd.os == .windows) "aion.lib" else "libaion.a";
        const merged = if (wd.os == .windows) merge.addPrefixedOutputFileArg("/OUT:", name) else merge.addOutputFileArg(name);
        merge.addArtifactArg(lib);
        merge.addFileArg(wd.dep.path(if (wd.os == .windows) "lib/wgpu_native.lib" else "lib/libwgpu_native.a"));
        const step = b.step("bundle", "Install aion's static library with wgpu-native's merged in (the Rust crate's download)");
        step.dependOn(&b.addInstallFileWithDir(merged, .prefix, b.fmt("bundle/{s}", .{name})).step);
    };

    // Unit tests.
    // On Windows the GPU run steps put wgpu-native's folder on PATH (see
    // `WgpuDep.prepareRun`), which copies the current process environment; that
    // is not relocatable across CI runners when setup-zig restores the
    // configuration cache. Regenerate the configuration each invocation;
    // compiled artifacts remain cached.
    b.graph.poisonCache();

    const test_step = b.step("test", "Run tests");
    const test_build_options = b.addOptions();
    test_build_options.addOption(bool, "multiversion", false);
    test_build_options.addOption(bool, "enable_gpu", false);

    const lib_tests = b.addTest(.{
        .name = "aion-test",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "build_options", .module = test_build_options.createModule() }},
        }),
    });
    // Test processes run one at a time (the GPU suite below chains after this
    // one): this Zig snapshot's build runner, on Windows, can miss a test
    // child's final output while another test child is still running, and then
    // fails the finished child with "test runner failed to respond" 60 s later.
    const run_lib_tests = b.addRunArtifact(lib_tests);
    test_step.dependOn(&run_lib_tests.step);

    // ---------------------------------------------------------------------
    // Benchmarks.
    // Run with: zig build bench -Doptimize=ReleaseFast -- [bench args]
    // ---------------------------------------------------------------------
    // Shared benchmark core (op list + unified reporter), imported by both the
    // CPU `bench` and the GPU `gpu-bench` so their ops and output stay in parity.
    const bench_kernels_mod = b.createModule(.{
        .root_source_file = b.path("src/bench/kernels.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "aion", .module = aion_mod },
        },
    });

    // Whole-model decode graphs (Gemma-4 E2B), shared for the same reason: a
    // model-shaped benchmark is only trustworthy if both benches build the SAME
    // graph, at the real shapes, with the real weight footprint.
    const bench_models_mod = b.createModule(.{
        .root_source_file = b.path("src/bench/models.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "aion", .module = aion_mod },
        },
    });

    const cpu_bench_run = addCpuBench(b, target, optimize, aion_mod, bench_kernels_mod, bench_models_mod);
    cpu_bench_run.addPassthruArgs();
    const bench_step = b.step("bench", "Build and run the CPU benchmark");
    bench_step.dependOn(&cpu_bench_run.step);

    // ---------------------------------------------------------------------
    // GPU backend test (the in-tree backend already compiled into `aion_mod`):
    //   zig build gpu-test     — build and run the GPU tests (kernels + public API)
    //   zig build gpu-check    — type-check only (used by zls build-on-save)
    // The test also runs as part of `zig build test` (it is its own
    // artifact because it links wgpu-native; `-Dgpu=false` opts out entirely).
    // ---------------------------------------------------------------------
    if (wgpu_dep) |wd| {
        const gpu_check = b.step("gpu-check", "Type-check the GPU backend (for zls)");
        const gpu_test = addGpuTest(b, target, optimize, aion_mod, wd, gpu_check);

        const gpu_test_step = b.step("gpu-test", "Build and run the GPU tests");
        gpu_test_step.dependOn(&addSerialRun(b, wd, gpu_test, null).step);
        // Fold the GPU tests into the default test suite, after the CPU suite
        // (see `run_lib_tests`); `gpu-test` keeps its own run so it does not pull
        // in the CPU suite.
        test_step.dependOn(&addSerialRun(b, wd, gpu_test, &run_lib_tests.step).step);

        // CPU-vs-GPU benchmark (separate artifact for GPU-specific workloads).
        //   zig build gpu-bench -Doptimize=ReleaseFast -- --m 1024 --n 1024 --k 1024
        const gpu_bench_run = addGpuBench(b, target, optimize, aion_mod, bench_kernels_mod, bench_models_mod, wd, gpu_check);
        gpu_bench_run.addPassthruArgs();
        const gpu_bench_step = b.step("gpu-bench", "Build and run the CPU-vs-GPU benchmark");
        gpu_bench_step.dependOn(&gpu_bench_run.step);
    }

    // ---------------------------------------------------------------------
    // Examples.
    // Run with:
    //   zig build examples -- [example args]
    //   zig build bench-examples -- [example args]
    // ---------------------------------------------------------------------
    const examples_step = b.step("examples", "Run all Zig examples under examples/");
    const bench_examples_step = b.step("bench-examples", "Run all examples in benchmark mode");

    var io_backend: std.Io.Threaded = .init_single_threaded;
    const io = io_backend.io();

    const examples_dir_opt: ?std.Io.Dir = std.Io.Dir.cwd().openDir(io, "examples", .{ .iterate = true }) catch |e| switch (e) {
        error.FileNotFound => null,
        else => @panic("failed to open examples directory"),
    };

    if (examples_dir_opt) |examples_dir| {
        var dir = examples_dir;
        defer dir.close(io);

        var it = dir.iterate();
        while (true) {
            const entry_opt = it.next(io) catch @panic("failed iterating examples directory");
            const entry = entry_opt orelse break;
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.name, ".zig")) continue;

            const stem: []const u8 = std.fs.path.stem(entry.name);
            const rel_path: []const u8 = b.fmt("examples/{s}", .{entry.name});

            const ex_mod = b.createModule(.{
                .root_source_file = b.path(rel_path),
                .target = target,
                .optimize = optimize,
                .imports = &.{
                    .{ .name = "aion", .module = aion_mod },
                },
            });

            const ex_exe = b.addExecutable(.{
                .name = b.fmt("aion-example-{s}", .{stem}),
                .root_module = ex_mod,
            });
            const run_ex = b.addRunArtifact(ex_exe);
            run_ex.addPassthruArgs();
            examples_step.dependOn(&run_ex.step);

            const run_ex_bench = b.addRunArtifact(ex_exe);
            run_ex_bench.addArgs(&.{ "--bench-iters", "10" });
            run_ex_bench.addPassthruArgs();
            bench_examples_step.dependOn(&run_ex_bench.step);
        }
    }

    // Just like flags, top level steps are also listed in the `--help` menu.
    //
    // The Zig build system is entirely implemented in userland, which means
    // that it cannot hook into private compiler APIs. All compilation work
    // orchestrated by the build system will result in other Zig compiler
    // subcommands being invoked with the right flags defined. You can observe
    // these invocations when one fails (or you pass a flag to increase
    // verbosity) to validate assumptions and diagnose problems.
    //
    // Lastly, the Zig build system is relatively simple and self-contained,
    // and reading its source code will allow you to master it.
}

const WgpuDep = struct {
    dep: *std.Build.Dependency,
    os: std.Target.Os.Tag,

    /// Platform filename of the wgpu-native dynamic library within the dep's `lib/`.
    fn runtimeLibName(self: WgpuDep) []const u8 {
        return switch (self.os) {
            .windows => "wgpu_native.dll",
            .macos => "libwgpu_native.dylib",
            else => "libwgpu_native.so",
        };
    }

    /// Link an in-tree GPU executable against the fetched wgpu-native as an
    /// ordinary shared library; the program then calls `wgpu.useLinked()`.
    /// The prebuilt's `lib/` also holds the static library, so on Windows (where
    /// `wgpu_native.lib` IS the static one) the import library is named outright.
    fn linkInto(self: WgpuDep, exe: *std.Build.Step.Compile) void {
        const lib_dir = self.dep.path("lib");
        const m = exe.root_module;
        if (self.os == .windows) {
            m.addObjectFile(self.dep.path("lib/wgpu_native.dll.lib"));
        } else {
            m.addLibraryPath(lib_dir);
            m.linkSystemLibrary("wgpu_native", .{ .preferred_link_mode = .dynamic, .use_pkg_config = .no });
            // Absolute: the package path is relative to the build root, and a
            // relative rpath resolves against wherever the binary is started.
            const db = self.dep.builder;
            const rel = db.root.joinString(db.allocator, "lib") catch @panic("OOM");
            const abs = std.Io.Dir.cwd().realPathFileAlloc(db.graph.io, rel, db.allocator) catch
                @panic("wgpu-native: cannot resolve the package's lib directory");
            m.addRPath(db.graph.cwdRelativePath(abs));
        }
    }

    /// Windows has no rpath: the run finds `wgpu_native.dll` through PATH.
    fn prepareRun(self: WgpuDep, b: *std.Build, run: *std.Build.Step.Run) void {
        if (self.os != .windows) return;
        const dir = self.dep.builder.root.joinString(b.allocator, "lib") catch @panic("OOM");
        const env = run.getEnvMap();
        const path = if (env.get("PATH")) |old| b.fmt("{s};{s}", .{ dir, old }) else dir;
        env.put("PATH", path) catch @panic("OOM");
    }
};

/// Select the prebuilt wgpu-native package matching the build target. Lazy:
/// returns null (triggering a fetch + build re-run) the first time, and null
/// for unsupported target triples (with a helpful message).
fn wgpuDependency(b: *std.Build, target: std.Build.ResolvedTarget) ?WgpuDep {
    const t = target.result;
    const name: ?[]const u8 = switch (t.os.tag) {
        .windows => if (t.cpu.arch == .x86_64) "wgpu_windows_x86_64" else null,
        .linux => switch (t.cpu.arch) {
            .x86_64 => "wgpu_linux_x86_64",
            .aarch64 => "wgpu_linux_aarch64",
            else => null,
        },
        .macos => switch (t.cpu.arch) {
            .aarch64 => "wgpu_macos_aarch64",
            .x86_64 => "wgpu_macos_x86_64",
            else => null,
        },
        else => null,
    };
    const dep_name = name orelse {
        std.debug.print("gpu: no prebuilt wgpu-native for {s}-{s}\n", .{ @tagName(t.cpu.arch), @tagName(t.os.tag) });
        return null;
    };
    const dep = b.lazyDependency(dep_name, .{}) orelse return null;
    return .{ .dep = dep, .os = t.os.tag };
}

/// Keep the raw `zig test` runner workaround, but provide the generated options
/// module that `cpu_backend.zig` imports directly.
/// The GPU test artifact (`src/tests_gpu.zig`): the kernel-level CPU-vs-GPU suite
/// and the public-API device tests. Its module imports the `aion` module (whose
/// in-tree gpu backend has the `wgpu` bindings and is built with enable_gpu=true —
/// the `test` runner's own `aion-test` is not, so the API's GPU paths would be
/// comptime-pruned there). It links wgpu-native and calls `wgpu.useLinked()`.
/// `check_step` gets a compile-only dependency for zls build-on-save; the returned
/// artifact is run by `gpu-test` and the default test suite.
fn addGpuTest(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    aion_mod: *std.Build.Module,
    wd: WgpuDep,
    check_step: *std.Build.Step,
) *std.Build.Step.Compile {
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    test_mod.addImport("aion", aion_mod);

    const gpu_test = b.addTest(.{ .name = "aion-gpu-test", .root_module = test_mod });
    wd.linkInto(gpu_test);
    check_step.dependOn(&gpu_test.step); // compile-only, for zls build-on-save
    return gpu_test;
}

/// Run a GPU test artifact, after `after` when given, so test processes never
/// overlap (see `run_lib_tests` in `build`).
fn addSerialRun(b: *std.Build, wd: WgpuDep, artifact: *std.Build.Step.Compile, after: ?*std.Build.Step) *std.Build.Step.Run {
    const run = b.addRunArtifact(artifact);
    wd.prepareRun(b, run);
    if (after) |step| run.step.dependOn(step);
    return run;
}

/// The CPU-vs-GPU benchmark exe (`zig build gpu-bench`). Like the test, it imports
/// The CPU benchmark artifact, living beside the backend it measures
/// (`backend/cpu/bench_cpu.zig`) exactly as `bench_gpu.zig` does, and sharing the op list
/// and the model graphs with it through `src/bench/`. Same shape as `addGpuBench` so the
/// two stay in parity.
fn addCpuBench(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    aion_mod: *std.Build.Module,
    bench_kernels_mod: *std.Build.Module,
    bench_models_mod: *std.Build.Module,
) *std.Build.Step.Run {
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/aion/backend/cpu/bench_cpu.zig"),
        .target = target,
        .optimize = optimize,
    });
    bench_mod.addImport("aion", aion_mod);
    bench_mod.addImport("bench_kernels", bench_kernels_mod);
    bench_mod.addImport("bench_models", bench_models_mod);

    const bench = b.addExecutable(.{ .name = "aion-bench", .root_module = bench_mod });
    return b.addRunArtifact(bench);
}

/// `aion` and links wgpu-native (`WgpuDep.linkInto`); kept separate from the main
/// `bench` exe because it runs GPU-specific workloads.
fn addGpuBench(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    aion_mod: *std.Build.Module,
    bench_kernels_mod: *std.Build.Module,
    bench_models_mod: *std.Build.Module,
    wd: WgpuDep,
    check_step: *std.Build.Step,
) *std.Build.Step.Run {
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("src/aion/backend/gpu/bench_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    bench_mod.addImport("aion", aion_mod);
    bench_mod.addImport("bench_kernels", bench_kernels_mod);
    bench_mod.addImport("bench_models", bench_models_mod);

    const bench = b.addExecutable(.{ .name = "aion-gpu-bench", .root_module = bench_mod });
    wd.linkInto(bench);
    const run = b.addRunArtifact(bench);
    wd.prepareRun(b, run);

    check_step.dependOn(&bench.step); // compile-only, for zls build-on-save
    return run;
}

