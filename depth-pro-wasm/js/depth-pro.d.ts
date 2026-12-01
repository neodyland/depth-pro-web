export function load(url?: string): Promise<void>;

export function infer(
  data: ImageData,
  fPx?: number,
): { depth: Float32Array; width: number; height: number };
