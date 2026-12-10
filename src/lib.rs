#![doc = include_str!("../README.md")]

#[cfg(all(target_os = "macos", feature = "metal-gpu"))]
pub mod gpu_metal;
pub mod params;
pub mod pool;
pub mod sha2_fast;
pub mod slh;
