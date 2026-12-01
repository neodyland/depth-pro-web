//@ts-ignore
import wasmSimd from "./build/raw-simd/depth_pro_wasm_bg.wasm";
//@ts-ignore
import wasm from "./build/raw/depth_pro_wasm_bg.wasm";
import { simd } from "wasm-feature-detect";
//@ts-ignore
import initSimd, {
  infer as wasmSimdInfer,
  load as wasmSimdLoad,
} from "./build/raw-simd/depth_pro_wasm.js";
//@ts-ignore
import init, { infer as wasmInfer, load as wasmLoad } from "./build/raw/depth_pro_wasm.js";

const canSimd = await simd();
await (canSimd ? initSimd : init)({ module_or_path: canSimd ? wasmSimd : wasm });

export async function load(url = "./weight.safetensors") {
  const b = new Uint8Array(await (await fetch(url)).arrayBuffer());
  (canSimd ? wasmSimdLoad : wasmLoad)(b);
}

export function infer(
  data: ImageData,
  fPx = 0,
): { depth: Float32Array; width: number; height: number } {
  const rgb = new Uint8Array(data.width * data.height * 3);
  for (let i = 0, j = 0; i < data.data.length; i += 4) {
    rgb[j++] = data.data[i];
    rgb[j++] = data.data[i + 1];
    rgb[j++] = data.data[i + 2];
  }
  const depth = (canSimd ? wasmSimdInfer : wasmInfer)(rgb, data.width, data.height, fPx);
  return { depth, width: data.width, height: data.height };
}
