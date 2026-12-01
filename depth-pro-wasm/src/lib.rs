use depth_pro::Model;
use std::sync::OnceLock;
use wasm_bindgen::prelude::*;

static INIT: OnceLock<Model> = OnceLock::new();

#[wasm_bindgen]
pub fn load(b: &[u8]) {
    let mut model = Model::load(b).unwrap();
    model.tune();
    INIT.set(model).ok();
}

#[wasm_bindgen]
pub fn infer(rgb: &[u8], w: usize, h: usize, f_px: f32) -> Vec<f32> {
    INIT.get().unwrap().infer(rgb, w, h, f_px)
}
