# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy>=2.3",
#     "safetensors>=0.6",
#     "huggingface-hub>=0.34",
# ]
# ///
import argparse
import json
import re
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.numpy import save_file

OUT = Path(__file__).resolve().parent.parent / "depth-pro" / "src" / "weight.safetensors"

CONV = 1
CONV_S2 = 2
DECONV = 3
PATCH = 4


def classify(name):
    if name == "encoder.patch_embed.proj.weight":
        return PATCH
    if re.fullmatch(r"encoder\.reassemble\.[0123]\.0\.weight", name):
        return 0
    if name in ("encoder.reassemble.0.1.weight", "encoder.reassemble.1.1.weight"):
        return DECONV
    if name == "encoder.reassemble.3.1.weight":
        return CONV_S2
    if re.fullmatch(r"decoder\.convs\.\d\.weight", name):
        return CONV
    if re.fullmatch(r"decoder\.fusions\.\d\.resnet\d\.residual\.[13]\.weight", name):
        return CONV
    if re.fullmatch(r"decoder\.fusions\.\d\.deconv\.weight", name):
        return DECONV
    if re.fullmatch(r"decoder\.fusions\.\d\.out_conv\.weight", name):
        return 0
    if name in ("head.0.weight", "head.2.weight"):
        return CONV
    if name == "head.1.weight":
        return DECONV
    if name == "head.4.weight":
        return 0
    if re.fullmatch(r"encoder\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12])\.weight", name):
        return 0
    return None


def transform(w, kind):
    if w.ndim == 2 or kind == 0:
        return w
    if kind == PATCH:
        return w.reshape(w.shape[0], -1)
    if kind in (CONV, CONV_S2):
        o, c, kh, kw = w.shape
        return np.ascontiguousarray(w.transpose(0, 2, 3, 1)).reshape(o, kh * kw * c)
    if kind == DECONV:
        ci, co, kh, kw = w.shape
        return np.ascontiguousarray(w.transpose(1, 2, 3, 0)).reshape(co * kh * kw, ci)
    raise ValueError(kind)


def quant(w):
    w = w.astype(np.float32)
    mx = np.abs(w).max(axis=1)
    inv = np.where(mx > 0, 127.0 / np.maximum(mx, 1e-30), 0.0)
    q = np.rint(w * inv[:, None]).clip(-127, 127).astype(np.int8)
    qf = q.astype(np.float32)
    d1 = (w * qf).sum(axis=1)
    d2 = (qf * qf).sum(axis=1)
    scale = np.where(d2 > 0, d1 / np.maximum(d2, 1e-30), mx / 127.0)
    scale = np.where(mx > 0, scale, 0.0).astype(np.float32)
    return q, scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="apple/DepthPro2-L")
    args = ap.parse_args()

    config = json.loads(Path(hf_hub_download(args.repo, "config.json")).read_text())
    model_path = hf_hub_download(args.repo, "model.safetensors")

    state = {}
    meta = {}
    with safe_open(model_path, framework="np") as f:
        for name in f.keys():
            t = f.get_tensor(name)
            kind = classify(name)
            if kind is None:
                state[name] = np.ascontiguousarray(t, dtype=np.float32)
                continue
            kh, kw = (int(t.shape[-2]), int(t.shape[-1])) if t.ndim == 4 else (1, 1)
            q, scale = quant(transform(t, kind))
            base = name.removesuffix(".weight")
            state[base + ".w"] = q
            state[base + ".scale"] = scale
            meta["op:" + base] = str(kind) if kind == 0 else f"{kind},{kh},{kw}"

    e = int(state["encoder.blocks.0.attn.qkv.w"].shape[1])
    depth = 1 + max(
        int(m.group(1)) for k in state if (m := re.match(r"encoder\.blocks\.(\d+)\.", k))
    )
    reg = int(state["encoder.reg_token"].size) // e
    mlp = int(state["encoder.blocks.0.mlp.fc1.w"].shape[0])
    act = "swiglu" if mlp == 8 * e else "gelu"
    patch = int(round((state["encoder.patch_embed.proj.w"].shape[1] / 3) ** 0.5))
    meta["cfg"] = (
        f"E={e} D={depth} R={reg} P={patch} M={mlp} A={act}"
        f" I={','.join(map(str, config['dims_reassemble']))}"
        f" J={config['dim_decoder']}"
        f" T={','.join(map(str, config['reassembled_blocks']))}"
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    bad = [
        k
        for k in state
        if k.endswith(".weight") and not re.search(r"(norm[12]|gamma_[12])\.weight$", k)
    ]
    assert not bad, bad
    save_file(state, str(OUT), metadata=meta)
    total = sum(t.nbytes for t in state.values())
    print(f"{args.repo} -> {OUT} ({total / 1e6:.1f} MB)")
    print(meta["cfg"])


if __name__ == "__main__":
    main()
