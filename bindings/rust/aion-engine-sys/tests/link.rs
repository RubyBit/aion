// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
//! Links the crate the way an application does and calls into aion. With `gpu`,
//! also the linked wgpu-native: `aion_gpu_adapters` answers only once a GPU
//! runtime is in place, whether or not the machine has a GPU.

use aion_engine_sys::*;
use core::ptr;

#[test]
fn cpu_context() {
    unsafe {
        let mut ctx = ptr::null_mut();
        assert_eq!(aion_context_create_cpu(1, 1, &mut ctx), AionStatus::AION_OK);
        assert!(!ctx.is_null());
        aion_context_destroy(ctx);
    }
}

/// The library reports build.zig.zon's `.version`; the crate must carry the same.
#[test]
fn version_matches_crate() {
    let native = unsafe { format!("{}.{}.{}", aion_version_major(), aion_version_minor(), aion_version_patch()) };
    assert_eq!(native, env!("CARGO_PKG_VERSION"));
}

#[cfg(not(feature = "gpu"))]
#[test]
fn no_gpu_backend() {
    let mut count = usize::MAX;
    assert_eq!(unsafe { aion_gpu_adapters(ptr::null_mut(), 0, &mut count) }, AionStatus::AION_UNSUPPORTED);
    assert_eq!(count, 0);
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_linked() {
    unsafe {
        let mut count = usize::MAX;
        assert_eq!(aion_gpu_adapters(ptr::null_mut(), 0, &mut count), AionStatus::AION_UNSUPPORTED, "no runtime yet");
        assert_eq!(aion_gpu_use_linked(), AionStatus::AION_OK);
        assert_eq!(aion_gpu_adapters(ptr::null_mut(), 0, &mut count), AionStatus::AION_OK);
        let mut infos = vec![core::mem::zeroed::<AionGpuAdapterInfo>(); count];
        assert_eq!(aion_gpu_adapters(infos.as_mut_ptr(), infos.len(), &mut count), AionStatus::AION_OK);
        for (i, info) in infos.iter().enumerate() {
            let name = core::ffi::CStr::from_ptr(info.name.as_ptr()).to_string_lossy();
            println!(
                "adapter {i}: {name} backend={:?} kind={:?} supported={}",
                info.backend, info.kind, info.supported
            );
        }
    }
}
