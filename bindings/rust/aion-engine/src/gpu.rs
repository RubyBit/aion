// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

//! GPUs, through wgpu-native (WebGPU): Metal on macOS, Vulkan or OpenGL on
//! Linux, D3D12, Vulkan or OpenGL on Windows. wgpu-native is linked as a shared
//! library that ships next to the program; see the `aion-engine-sys` README.

use crate::error::{Result, check};
use aion_engine_sys as sys;
use std::sync::OnceLock;

/// Which GPU to register, and how. `Default` lets wgpu choose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct GpuOptions {
    pub power: Power,
    /// `None`: whichever the platform prefers.
    pub backend: Option<Backend>,
    /// An index into [`adapters`]. `None`: chosen by `power` and `backend`.
    pub adapter: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Power {
    #[default]
    Default,
    Low,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    Vulkan,
    D3d12,
    Metal,
    Gl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AdapterKind {
    Discrete,
    Integrated,
    /// A software rasterizer.
    Cpu,
    Unknown,
}

/// A GPU the machine offers.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Adapter {
    pub name: String,
    /// The PCI vendor id, 0 when unknown.
    pub vendor_id: u32,
    /// `None` for a backend aion does not name.
    pub backend: Option<Backend>,
    pub kind: AdapterKind,
    /// Whether aion can run on it (it needs 16-bit floats in shaders).
    pub supported: bool,
}

/// The GPUs this machine offers. Entry `i` is
/// [`GpuOptions::adapter`]` = Some(i)`. The same GPU can appear once per backend
/// (Vulkan and OpenGL, say). Empty on a machine without one.
pub fn adapters() -> Result<Vec<Adapter>> {
    link()?;
    let mut count = 0;
    // SAFETY: a count-only query.
    check(unsafe { sys::aion_gpu_adapters(std::ptr::null_mut(), 0, &mut count) })?;
    let mut raw: Vec<sys::AionGpuAdapterInfo> = Vec::with_capacity(count);
    // SAFETY: room for `count` entries, which the call fills.
    check(unsafe { sys::aion_gpu_adapters(raw.as_mut_ptr(), count, &mut count) })?;
    unsafe { raw.set_len(count.min(raw.capacity())) };
    Ok(raw
        .iter()
        .map(|a| Adapter {
            name: {
                let bytes: Vec<u8> = a.name.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
                String::from_utf8_lossy(&bytes).into_owned()
            },
            vendor_id: a.vendor_id,
            backend: backend_from_c(a.backend),
            kind: match a.kind {
                sys::AionGpuAdapterKind::AION_GPU_ADAPTER_DISCRETE => AdapterKind::Discrete,
                sys::AionGpuAdapterKind::AION_GPU_ADAPTER_INTEGRATED => AdapterKind::Integrated,
                sys::AionGpuAdapterKind::AION_GPU_ADAPTER_CPU => AdapterKind::Cpu,
                _ => AdapterKind::Unknown,
            },
            supported: a.supported != 0,
        })
        .collect())
}

/// Connect aion to the wgpu-native this crate links, once per process.
pub(crate) fn link() -> Result<()> {
    // The outcome, error included: a later caller gets this one's message, not
    // whatever its own thread failed at last.
    static LINKED: OnceLock<Result<()>> = OnceLock::new();
    // SAFETY: no arguments.
    LINKED.get_or_init(|| check(unsafe { sys::aion_gpu_use_linked() })).clone()
}

fn backend_from_c(b: sys::AionGpuBackend) -> Option<Backend> {
    Some(match b {
        sys::AionGpuBackend::AION_GPU_BACKEND_VULKAN => Backend::Vulkan,
        sys::AionGpuBackend::AION_GPU_BACKEND_D3D12 => Backend::D3d12,
        sys::AionGpuBackend::AION_GPU_BACKEND_METAL => Backend::Metal,
        sys::AionGpuBackend::AION_GPU_BACKEND_GL => Backend::Gl,
        _ => return None,
    })
}

impl GpuOptions {
    pub(crate) fn to_c(self) -> sys::AionGpuOptions {
        sys::AionGpuOptions {
            power: match self.power {
                Power::Default => sys::AionGpuPower::AION_GPU_POWER_DEFAULT,
                Power::Low => sys::AionGpuPower::AION_GPU_POWER_LOW,
                Power::High => sys::AionGpuPower::AION_GPU_POWER_HIGH,
            },
            backend: match self.backend {
                None => sys::AionGpuBackend::AION_GPU_BACKEND_ANY,
                Some(Backend::Vulkan) => sys::AionGpuBackend::AION_GPU_BACKEND_VULKAN,
                Some(Backend::D3d12) => sys::AionGpuBackend::AION_GPU_BACKEND_D3D12,
                Some(Backend::Metal) => sys::AionGpuBackend::AION_GPU_BACKEND_METAL,
                Some(Backend::Gl) => sys::AionGpuBackend::AION_GPU_BACKEND_GL,
            },
            adapter_index: self.adapter.map_or(-1, |i| i32::try_from(i).unwrap_or(i32::MAX)),
        }
    }
}
