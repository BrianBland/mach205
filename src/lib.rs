#![doc = include_str!("../README.md")]

pub mod keccak;
pub mod params;
pub mod pool;
pub mod sha2;
pub mod slh;
pub mod slh_shake;
pub mod lean_sphincs;

/// Backwards-compatible alias for [`sha2`].
pub use sha2 as sha2_fast;
/// Backwards-compatible alias for [`keccak`].
pub use keccak as keccak_fast;

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod gpu_metal;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod gpu_metal_shake;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod gpu_metal_verify;

#[cfg(all(target_os = "linux", feature = "rocm-gpu"))]
pub mod gpu_rocm;
