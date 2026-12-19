// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Root of the `aion_wgpu_linked` object, a separate member of the `aion` static
//! archive. It is the only code in the archive that references wgpu-native
//! symbols. A linker pulls an archive member in only when the program references
//! one of its symbols, so a host that never calls `aion_gpu_use_linked` never
//! needs wgpu-native to link. A host that does call it links wgpu-native itself,
//! as a static library or an ordinary shared library: the link decides which.
//!
//! This object cannot share the core's globals, so it hands the table to the core
//! through `aion_gpu_install_linked`, an export of the core meant only for it.

const procs = @import("wgpu_procs.zig");

/// The core's entry (`c_api.zig`). Returns an `AionStatus`.
extern fn aion_gpu_install_linked(table: *const procs.Procs) c_int;

/// See `aion_gpu_use_linked` in `include/aion.h`.
export fn aion_gpu_use_linked() c_int {
    const table = procs.linked();
    return aion_gpu_install_linked(&table);
}
