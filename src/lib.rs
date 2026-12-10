#![doc = include_str!("../README.md")]

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod gpu_metal;
#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod gpu_metal_shake;
pub mod params;
pub mod pool;
pub mod sha2_fast;
pub mod slh;
pub mod keccak_fast;
pub mod slh_shake;
#[cfg(target_arch = "x86_64")]
mod keccak_x86;
#[cfg(target_arch = "x86_64")]
mod sha2_x86;
