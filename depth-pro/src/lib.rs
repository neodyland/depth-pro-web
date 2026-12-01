pub mod global;
mod math;
mod model;
mod quant;
pub use global::{Cfg, IMAGENET_MEAN, IMAGENET_STD, Op};
pub use model::{Model, Scratch};
mod ckpt;

#[cfg(feature = "rust")]
pub static WEIGHTS: &[u8] = include_bytes!("./weight.safetensors");
