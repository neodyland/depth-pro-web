use crate::ckpt::{Checkpoint, STResult};
use crate::global::{Cfg, HEAD_DIM, IMAGENET_MEAN, IMAGENET_STD, Kind, Op, parse_op};
use crate::math::{acc_bias_gamma, add_bias_rows, gelu_rows, ln_rows, silu_mul, softmax_rows};
use crate::quant::{QMat, gemm, quant_cols, quant_rows};
#[cfg(not(feature = "wasm"))]
use std::time::Instant;
#[cfg(feature = "wasm")]
use web_time::Instant;

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(ckpt: &Checkpoint, name: &str) -> STResult<Self> {
        Ok(Self {
            w: ckpt.f32(format!("{name}.weight"))?.0,
            b: ckpt.f32(format!("{name}.bias"))?.0,
        })
    }
}

struct Layer {
    m: QMat,
    op: Op,
    b: Option<Vec<f32>>,
}

impl Layer {
    fn load(ckpt: &Checkpoint, name: &str) -> STResult<Self> {
        let op = ckpt
            .meta(&format!("op:{name}"))
            .and_then(parse_op)
            .unwrap_or(Op::lin());
        let b = ckpt.f32(format!("{name}.bias")).ok().map(|t| t.0);
        Ok(Self {
            m: QMat::load(ckpt, name)?,
            op,
            b,
        })
    }
}

struct Block {
    norm1: Norm,
    qkv: QMat,
    proj: QMat,
    pb: Vec<f32>,
    g1: Vec<f32>,
    g2: Vec<f32>,
    norm2: Norm,
    fc1: QMat,
    b1: Vec<f32>,
    fc2: QMat,
    b2: Vec<f32>,
}

impl Block {
    fn load(ckpt: &Checkpoint, i: usize) -> STResult<Self> {
        let p = format!("encoder.blocks.{i}");
        Ok(Self {
            norm1: Norm::load(ckpt, &format!("{p}.norm1"))?,
            qkv: QMat::load(ckpt, &format!("{p}.attn.qkv"))?,
            proj: QMat::load(ckpt, &format!("{p}.attn.proj"))?,
            pb: ckpt.f32(format!("{p}.attn.proj.bias"))?.0,
            g1: ckpt.f32(format!("{p}.gamma_1"))?.0,
            g2: ckpt.f32(format!("{p}.gamma_2"))?.0,
            norm2: Norm::load(ckpt, &format!("{p}.norm2"))?,
            fc1: QMat::load(ckpt, &format!("{p}.mlp.fc1"))?,
            b1: ckpt.f32(format!("{p}.mlp.fc1.bias"))?.0,
            fc2: QMat::load(ckpt, &format!("{p}.mlp.fc2"))?,
            b2: ckpt.f32(format!("{p}.mlp.fc2.bias"))?.0,
        })
    }
}

struct Fusion {
    r1: Option<(Layer, Layer)>,
    r2: (Layer, Layer),
    deconv: Layer,
    out: Layer,
}

impl Fusion {
    fn load(ckpt: &Checkpoint, i: usize, skip: bool) -> STResult<Self> {
        let p = format!("decoder.fusions.{i}");
        let pair = |n: &str| -> STResult<(Layer, Layer)> {
            Ok((
                Layer::load(ckpt, &format!("{p}.{n}.residual.1"))?,
                Layer::load(ckpt, &format!("{p}.{n}.residual.3"))?,
            ))
        };
        Ok(Self {
            r1: if skip { Some(pair("resnet1")?) } else { None },
            r2: pair("resnet2")?,
            deconv: Layer::load(ckpt, &format!("{p}.deconv"))?,
            out: Layer::load(ckpt, &format!("{p}.out_conv"))?,
        })
    }
}

pub struct Model {
    cfg: Cfg,
    patch: Layer,
    cls: Vec<f32>,
    reg: Vec<f32>,
    blocks: Vec<Block>,
    ra: [Layer; 4],
    ra_up: [Layer; 2],
    ra_down: Layer,
    dconvs: [Layer; 4],
    fusions: [Fusion; 4],
    head0: Layer,
    head1: Layer,
    head2: Layer,
    head4: Layer,
    pub profile: Profile,
}

pub struct Profile {
    pub mode: u8,
}

impl Default for Profile {
    fn default() -> Self {
        Self { mode: 2 }
    }
}

impl std::fmt::Display for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "simd_mode: {}",
            match self.mode {
                2 => "manual",
                1 => "auto_wide",
                _ => "auto",
            }
        )
    }
}

impl Model {
    pub fn load(b: &[u8]) -> STResult<Self> {
        let ckpt = Checkpoint::from_bytes(b)?;
        let cfg = ckpt
            .meta("cfg")
            .and_then(Cfg::parse)
            .ok_or(safetensors::SafeTensorError::TensorNotFound("cfg".into()))?;
        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(Block::load(&ckpt, i)?);
        }
        let fusions = [
            Fusion::load(&ckpt, 0, true)?,
            Fusion::load(&ckpt, 1, true)?,
            Fusion::load(&ckpt, 2, true)?,
            Fusion::load(&ckpt, 3, false)?,
        ];
        Ok(Self {
            patch: Layer::load(&ckpt, "encoder.patch_embed.proj")?,
            cls: ckpt.f32("encoder.cls_token".to_string())?.0,
            reg: ckpt.f32("encoder.reg_token".to_string())?.0,
            blocks,
            ra: [
                Layer::load(&ckpt, "encoder.reassemble.0.0")?,
                Layer::load(&ckpt, "encoder.reassemble.1.0")?,
                Layer::load(&ckpt, "encoder.reassemble.2.0")?,
                Layer::load(&ckpt, "encoder.reassemble.3.0")?,
            ],
            ra_up: [
                Layer::load(&ckpt, "encoder.reassemble.0.1")?,
                Layer::load(&ckpt, "encoder.reassemble.1.1")?,
            ],
            ra_down: Layer::load(&ckpt, "encoder.reassemble.3.1")?,
            dconvs: [
                Layer::load(&ckpt, "decoder.convs.0")?,
                Layer::load(&ckpt, "decoder.convs.1")?,
                Layer::load(&ckpt, "decoder.convs.2")?,
                Layer::load(&ckpt, "decoder.convs.3")?,
            ],
            fusions,
            head0: Layer::load(&ckpt, "head.0")?,
            head1: Layer::load(&ckpt, "head.1")?,
            head2: Layer::load(&ckpt, "head.2")?,
            head4: Layer::load(&ckpt, "head.4")?,
            profile: Profile::default(),
            cfg,
        })
    }

    pub fn tune(&mut self) {
        let q = &self.blocks[0].fc1;
        let (m, k, n) = (96usize, q.k, q.n);
        let a = vec![1i8; m * k];
        let sc = vec![1.0f32; m];
        let mut out = vec![0.0f32; m * n];
        let mut best = 0u8;
        let mut best_t = u128::MAX;
        for mode in 0..3u8 {
            let now = Instant::now();
            for _ in 0..3 {
                match mode {
                    2 => q.run::<2>(&a, k, &sc, m, &mut out, n, false),
                    1 => q.run::<1>(&a, k, &sc, m, &mut out, n, false),
                    _ => q.run::<0>(&a, k, &sc, m, &mut out, n, false),
                }
            }
            let t = now.elapsed().as_micros();
            if t < best_t {
                best_t = t;
                best = mode;
            }
        }
        self.profile.mode = best;
    }

    pub fn infer(&self, rgb: &[u8], w: usize, h: usize, f_px: f32) -> Vec<f32> {
        match self.profile.mode {
            2 => self.infer_with::<2>(rgb, w, h, f_px),
            1 => self.infer_with::<1>(rgb, w, h, f_px),
            _ => self.infer_with::<0>(rgb, w, h, f_px),
        }
    }

    fn infer_with<const MODE: u8>(&self, rgb: &[u8], w: usize, h: usize, f_px: f32) -> Vec<f32> {
        let cfg = &self.cfg;
        let hp = (h + 31) & !31;
        let wp = (w + 31) & !31;
        let hg = hp / cfg.patch;
        let wg = wp / cfg.patch;
        let t = 1 + cfg.reg + hg * wg;
        let mut s = Scratch::new(hp, wp, hg, wg, t, cfg.embed, cfg.reg, cfg.mlp_hidden);
        s.prepare(rgb, w, h);
        s.patchify::<MODE>(&self.patch, &self.cls, &self.reg);
        s.build_rope();
        let mut next = 0;
        for (i, block) in self.blocks.iter().enumerate() {
            s.block_forward::<MODE>(block, cfg.swiglu);
            if next < 4 && i == cfg.tap_blocks[next] {
                s.tap(next);
                next += 1;
            }
        }
        let l = s.reassemble::<MODE>(&self.ra, &self.ra_up, &self.ra_down);
        let x0 = s.conv_map::<MODE>(&self.dconvs[3], &l[3], hg / 2, wg / 2);
        let mut x = s.fusion::<MODE>(&self.fusions[3], None, &x0, hg / 2, wg / 2);
        let mut sh = hg;
        let mut sw = wg;
        for i in (0..3).rev() {
            let skip = s.conv_map::<MODE>(&self.dconvs[i], &l[i], sh, sw);
            x = s.fusion::<MODE>(&self.fusions[i], Some(&skip), &x, sh, sw);
            sh *= 2;
            sw *= 2;
        }
        let inv = s.head::<MODE>(
            &self.head0,
            &self.head1,
            &self.head2,
            &self.head4,
            &x,
            hp / 2,
            wp / 2,
        );
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let v = inv[y * wp + x];
                if f_px > 0.0 {
                    out.push(f_px / (w as f32 * v));
                } else {
                    out.push(v);
                }
            }
        }
        out
    }
}

pub struct Scratch {
    hp: usize,
    wp: usize,
    hg: usize,
    wg: usize,
    t: usize,
    e: usize,
    nreg: usize,
    img: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    hq: Vec<i8>,
    hs: Vec<f32>,
    qkv: Vec<f32>,
    qs: Vec<f32>,
    qq: Vec<i8>,
    qqsc: Vec<f32>,
    kq: Vec<i8>,
    kqsc: Vec<f32>,
    sc: Vec<f32>,
    sq: Vec<i8>,
    sqsc: Vec<f32>,
    vb: Vec<i8>,
    vsc: Vec<f32>,
    attn: Vec<f32>,
    buf: Vec<f32>,
    bufm: Vec<f32>,
    bufq: Vec<i8>,
    bufsc: Vec<f32>,
    rowf: Vec<f32>,
    rowq: Vec<i8>,
    rowsc: Vec<f32>,
    rowo: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    taps: [Vec<f32>; 4],
}

fn rope_row_s<S: fearless_simd::Simd>(
    simd: S,
    row: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    scale: f32,
) {
    use fearless_simd::{SimdBase, f32x4};
    let half = HEAD_DIM / 2;
    let sv = simd.splat_f32x4(scale);
    let mut j = 0;
    while j + 4 <= half {
        let c = f32x4::from_slice(simd, &cos[j..j + 4]);
        let s = f32x4::from_slice(simd, &sin[j..j + 4]);
        let a = f32x4::from_slice(simd, &row[j..j + 4]);
        let b = f32x4::from_slice(simd, &row[j + half..j + half + 4]);
        let o1 = simd.mul_f32x4(
            simd.sub_f32x4(simd.mul_f32x4(a, c), simd.mul_f32x4(b, s)),
            sv,
        );
        let o2 = simd.mul_f32x4(
            simd.add_f32x4(simd.mul_f32x4(b, c), simd.mul_f32x4(a, s)),
            sv,
        );
        row[j..j + 4].copy_from_slice(&o1.to_array());
        row[j + half..j + half + 4].copy_from_slice(&o2.to_array());
        j += 4;
    }
}

const B: usize = 128;

impl Scratch {
    fn new(
        hp: usize,
        wp: usize,
        hg: usize,
        wg: usize,
        t: usize,
        e: usize,
        nreg: usize,
        hidden: usize,
    ) -> Self {
        let np = t * e;
        let half = hg * wg * HEAD_DIM / 2;
        Self {
            hp,
            wp,
            hg,
            wg,
            t,
            e,
            nreg,
            img: vec![0.0; 3 * hp * wp],
            x: vec![0.0; np],
            h: vec![0.0; np],
            hq: vec![0; np],
            hs: vec![0.0; t],
            qkv: vec![0.0; t * 3 * e],
            qs: vec![0.0; t * HEAD_DIM],
            qq: vec![0; t * HEAD_DIM],
            qqsc: vec![0.0; t],
            kq: vec![0; t * HEAD_DIM],
            kqsc: vec![0.0; t],
            sc: vec![0.0; t * t],
            sq: vec![0; t * t],
            sqsc: vec![0.0; t],
            vb: vec![0; HEAD_DIM * t],
            vsc: vec![0.0; HEAD_DIM],
            attn: vec![0.0; np],
            buf: vec![0.0; np],
            bufm: vec![0.0; t * hidden],
            bufq: vec![0; t * hidden],
            bufsc: vec![0.0; t],
            rowf: Vec::new(),
            rowq: Vec::new(),
            rowsc: Vec::new(),
            rowo: Vec::new(),
            cos: vec![0.0; half],
            sin: vec![0.0; half],
            taps: std::array::from_fn(|_| Vec::new()),
        }
    }

    fn ensure(&mut self, rows: usize, k: usize) {
        if self.rowf.len() < rows * k {
            self.rowf = vec![0.0; rows * k];
        }
        if self.rowq.len() < rows * k {
            self.rowq = vec![0; rows * k];
        }
        if self.rowsc.len() < rows {
            self.rowsc = vec![0.0; rows];
        }
    }

    fn prepare(&mut self, rgb: &[u8], w: usize, h: usize) {
        let (hp, wp) = (self.hp, self.wp);
        for c in 0..3 {
            let mean = IMAGENET_MEAN[c];
            let std = IMAGENET_STD[c];
            for y in 0..hp {
                let sy = y.min(h - 1);
                for x in 0..wp {
                    let sx = x.min(w - 1);
                    let v = rgb[(sy * w + sx) * 3 + c] as f32 / 255.0;
                    self.img[c * hp * wp + y * wp + x] = (v - mean) / std;
                }
            }
        }
    }

    fn patchify<const MODE: u8>(&mut self, patch: &Layer, cls: &[f32], reg: &[f32]) {
        let (hg, wg, e, nreg) = (self.hg, self.wg, self.e, self.nreg);
        let p = patch.op.kh;
        let k = patch.m.k;
        let np = hg * wg;
        for b0 in (0..np).step_by(B) {
            let bs = (np - b0).min(B);
            self.ensure(bs, k);
            for r in 0..bs {
                let pos = b0 + r;
                let (py, px) = (pos / wg, pos % wg);
                for c in 0..3 {
                    for dy in 0..p {
                        let from = c * self.hp * self.wp + (py * p + dy) * self.wp + px * p;
                        let to = r * k + c * p * p + dy * p;
                        self.rowf[to..to + p].copy_from_slice(&self.img[from..from + p]);
                    }
                }
            }
            quant_rows(&self.rowf, k, &mut self.rowq, k, &mut self.rowsc, bs, k);
            patch.m.run::<MODE>(
                &self.rowq,
                k,
                &self.rowsc,
                bs,
                &mut self.x[(1 + nreg + b0) * e..],
                e,
                false,
            );
        }
        if let Some(b) = &patch.b {
            add_bias_rows(&mut self.x[(1 + nreg) * e..(1 + nreg + np) * e], b, e);
        }
        self.x[..e].copy_from_slice(cls);
        for r in 0..nreg {
            self.x[(1 + r) * e..(1 + r) * e + e].copy_from_slice(&reg[r * e..(r + 1) * e]);
        }
    }

    fn build_rope(&mut self) {
        let (hg, wg) = (self.hg, self.wg);
        let denom = hg.max(wg) as f32;
        let half = HEAD_DIM / 2;
        for pos in 0..hg * wg {
            let (y, x) = (pos / wg, pos % wg);
            let ch = 2.0 * (y as f32 + 0.5) / denom - 1.0;
            let cw = 2.0 * (x as f32 + 0.5) / denom - 1.0;
            for j in 0..16 {
                let per = 100.0f32.powf(j as f32 / 16.0);
                let th = std::f32::consts::TAU * ch / per;
                let tw = std::f32::consts::TAU * cw / per;
                self.cos[pos * half + j] = th.cos();
                self.sin[pos * half + j] = th.sin();
                self.cos[pos * half + 16 + j] = tw.cos();
                self.sin[pos * half + 16 + j] = tw.sin();
            }
        }
    }

    fn rope_row(row: &mut [f32], cos: &[f32], sin: &[f32], scale: f32) {
        fearless_simd::dispatch!(
            fearless_simd::Level::new(),
            simd => rope_row_s(simd, row, cos, sin, scale)
        );
    }

    fn tap(&mut self, level: usize) {
        let start = 1 + self.nreg;
        let np = self.hg * self.wg;
        let e = self.e;
        self.taps[level] = self.x[start * e..start * e + np * e].to_vec();
    }

    fn block_forward<const MODE: u8>(&mut self, block: &Block, swiglu: bool) {
        let (t, e, nreg) = (self.t, self.e, self.nreg);
        let heads = e / HEAD_DIM;
        ln_rows(
            &block.norm1.w,
            &block.norm1.b,
            &self.x,
            &mut self.h,
            0,
            t,
            e,
        );
        quant_rows(&self.h, e, &mut self.hq, e, &mut self.hs, t, e);
        block
            .qkv
            .run::<MODE>(&self.hq, e, &self.hs, t, &mut self.qkv, 3 * e, false);
        let half = HEAD_DIM / 2;
        for head in 0..heads {
            let qoff = head * HEAD_DIM;
            let koff = e + qoff;
            let voff = 2 * e + qoff;
            for pos in 0..t {
                let dst = &mut self.qs[pos * HEAD_DIM..pos * HEAD_DIM + HEAD_DIM];
                let src = &self.qkv[pos * 3 * e + qoff..pos * 3 * e + qoff + HEAD_DIM];
                for (d, s) in dst.iter_mut().zip(src.iter()) {
                    *d = *s * 0.125;
                }
                if pos > nreg {
                    let p = pos - 1 - nreg;
                    Self::rope_row(
                        dst,
                        &self.cos[p * half..p * half + half],
                        &self.sin[p * half..p * half + half],
                        1.0,
                    );
                }
            }
            quant_rows(
                &self.qs,
                HEAD_DIM,
                &mut self.qq,
                HEAD_DIM,
                &mut self.qqsc,
                t,
                HEAD_DIM,
            );
            for pos in 0..t {
                let dst = &mut self.qs[pos * HEAD_DIM..pos * HEAD_DIM + HEAD_DIM];
                let src = &self.qkv[pos * 3 * e + koff..pos * 3 * e + koff + HEAD_DIM];
                dst.copy_from_slice(src);
                if pos > nreg {
                    let p = pos - 1 - nreg;
                    Self::rope_row(
                        dst,
                        &self.cos[p * half..p * half + half],
                        &self.sin[p * half..p * half + half],
                        1.0,
                    );
                }
            }
            quant_rows(
                &self.qs,
                HEAD_DIM,
                &mut self.kq,
                HEAD_DIM,
                &mut self.kqsc,
                t,
                HEAD_DIM,
            );
            gemm::<false, MODE>(
                &self.qq,
                HEAD_DIM,
                &self.qqsc,
                t,
                &self.kq,
                &self.kqsc,
                t,
                HEAD_DIM,
                &mut self.sc,
                t,
            );
            softmax_rows(&mut self.sc, t);
            quant_rows(&self.sc, t, &mut self.sq, t, &mut self.sqsc, t, t);
            quant_cols(
                &self.qkv[voff..],
                3 * e,
                &mut self.vb,
                &mut self.vsc,
                t,
                HEAD_DIM,
            );
            gemm::<false, MODE>(
                &self.sq,
                t,
                &self.sqsc,
                t,
                &self.vb,
                &self.vsc,
                HEAD_DIM,
                t,
                &mut self.attn[qoff..],
                e,
            );
        }
        quant_rows(&self.attn, e, &mut self.hq, e, &mut self.hs, t, e);
        block
            .proj
            .run::<MODE>(&self.hq, e, &self.hs, t, &mut self.buf, e, false);
        acc_bias_gamma(&mut self.x, &self.buf, &block.pb, &block.g1, e);
        ln_rows(
            &block.norm2.w,
            &block.norm2.b,
            &self.x,
            &mut self.h,
            0,
            t,
            e,
        );
        quant_rows(&self.h, e, &mut self.hq, e, &mut self.hs, t, e);
        let hidden = block.fc1.n;
        block
            .fc1
            .run::<MODE>(&self.hq, e, &self.hs, t, &mut self.bufm, hidden, false);
        let act = if swiglu { hidden / 2 } else { hidden };
        add_bias_rows(&mut self.bufm[..t * hidden], &block.b1, hidden);
        if swiglu {
            silu_mul(&mut self.bufm, act);
        } else {
            gelu_rows(&mut self.bufm[..t * act]);
        }
        quant_rows(
            &self.bufm,
            hidden,
            &mut self.bufq,
            act,
            &mut self.bufsc,
            t,
            act,
        );
        block
            .fc2
            .run::<MODE>(&self.bufq, act, &self.bufsc, t, &mut self.buf, e, false);
        acc_bias_gamma(&mut self.x, &self.buf, &block.b2, &block.g2, e);
    }

    fn lin_map<const MODE: u8>(&mut self, layer: &Layer, src: &[f32]) -> Vec<f32> {
        let rows = src.len() / layer.m.k;
        let co = layer.m.n;
        let mut dst = vec![0.0; rows * co];
        self.ensure(rows, layer.m.k);
        quant_rows(
            src,
            layer.m.k,
            &mut self.rowq,
            layer.m.k,
            &mut self.rowsc,
            rows,
            layer.m.k,
        );
        layer.m.run::<MODE>(
            &self.rowq,
            layer.m.k,
            &self.rowsc,
            rows,
            &mut dst,
            co,
            false,
        );
        if let Some(b) = &layer.b {
            add_bias_rows(&mut dst, b, co);
        }
        dst
    }

    fn conv_map<const MODE: u8>(
        &mut self,
        layer: &Layer,
        src: &[f32],
        sh: usize,
        sw: usize,
    ) -> Vec<f32> {
        let op = layer.op;
        let ci = layer.m.k / (op.kh * op.kw);
        let (oh, ow) = op.out_shape(sh, sw);
        let co = layer.m.n;
        let k = layer.m.k;
        let np = oh * ow;
        let mut dst = vec![0.0; np * co];
        let stride = if op.kind == Kind::ConvS2 { 2 } else { 1 };
        let p = op.kh / 2;
        for b0 in (0..np).step_by(B) {
            let bs = (np - b0).min(B);
            self.ensure(bs, k);
            for r in 0..bs {
                let pos = b0 + r;
                let (y, x) = (pos / ow, pos % ow);
                for dy in 0..op.kh {
                    for dx in 0..op.kw {
                        let yy = (y * stride + dy) as isize - p as isize;
                        let xx = (x * stride + dx) as isize - p as isize;
                        let to = r * k + (dy * op.kw + dx) * ci;
                        if yy >= 0 && xx >= 0 && (yy as usize) < sh && (xx as usize) < sw {
                            let from = (yy as usize * sw + xx as usize) * ci;
                            self.rowf[to..to + ci].copy_from_slice(&src[from..from + ci]);
                        } else {
                            self.rowf[to..to + ci].fill(0.0);
                        }
                    }
                }
            }
            quant_rows(&self.rowf, k, &mut self.rowq, k, &mut self.rowsc, bs, k);
            layer.m.run::<MODE>(
                &self.rowq,
                k,
                &self.rowsc,
                bs,
                &mut dst[b0 * co..],
                co,
                false,
            );
        }
        if let Some(b) = &layer.b {
            add_bias_rows(&mut dst, b, co);
        }
        dst
    }

    fn deconv_map<const MODE: u8>(
        &mut self,
        layer: &Layer,
        src: &[f32],
        sh: usize,
        sw: usize,
    ) -> Vec<f32> {
        let op = layer.op;
        let ci = layer.m.k;
        let offs = op.kh * op.kw;
        let co = layer.m.n / offs;
        let (oh, ow) = op.out_shape(sh, sw);
        let np = sh * sw;
        let n = layer.m.n;
        let mut dst = vec![0.0; oh * ow * co];
        if self.rowo.len() < B * n {
            self.rowo = vec![0.0; B * n];
        }
        for b0 in (0..np).step_by(B) {
            let bs = (np - b0).min(B);
            self.ensure(bs, ci);
            quant_rows(
                &src[b0 * ci..],
                ci,
                &mut self.rowq,
                ci,
                &mut self.rowsc,
                bs,
                ci,
            );
            layer
                .m
                .run::<MODE>(&self.rowq, ci, &self.rowsc, bs, &mut self.rowo, n, false);
            for r in 0..bs {
                let pos = b0 + r;
                let (y, x) = (pos / sw, pos % sw);
                let ro = &self.rowo[r * n..r * n + n];
                let bias = layer.b.as_deref();
                for off in 0..offs {
                    let yy = y * op.kh + off / op.kw;
                    let xx = x * op.kw + off % op.kw;
                    let dcol = (yy * ow + xx) * co;
                    for c in 0..co {
                        let mut v = ro[c * offs + off];
                        if let Some(b) = bias {
                            v += b[c];
                        }
                        dst[dcol + c] = v;
                    }
                }
            }
        }
        dst
    }

    fn reassemble<const MODE: u8>(
        &mut self,
        ra: &[Layer; 4],
        ra_up: &[Layer; 2],
        ra_down: &Layer,
    ) -> [Vec<f32>; 4] {
        let (hg, wg) = (self.hg, self.wg);
        let mut proj: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::new());
        for i in 0..4 {
            let tap = std::mem::take(&mut self.taps[i]);
            proj[i] = self.lin_map::<MODE>(&ra[i], &tap);
        }
        [
            self.deconv_map::<MODE>(&ra_up[0], &proj[0], hg, wg),
            self.deconv_map::<MODE>(&ra_up[1], &proj[1], hg, wg),
            proj[2].clone(),
            self.conv_map::<MODE>(ra_down, &proj[3], hg, wg),
        ]
    }

    fn resnet<const MODE: u8>(
        &mut self,
        pair: &(Layer, Layer),
        x: &[f32],
        sh: usize,
        sw: usize,
    ) -> Vec<f32> {
        let mut t = x.to_vec();
        for v in t.iter_mut() {
            *v = v.max(0.0);
        }
        t = self.conv_map::<MODE>(&pair.0, &t, sh, sw);
        for v in t.iter_mut() {
            *v = v.max(0.0);
        }
        t = self.conv_map::<MODE>(&pair.1, &t, sh, sw);
        for (o, a) in t.iter_mut().zip(x.iter()) {
            *o += *a;
        }
        t
    }

    fn fusion<const MODE: u8>(
        &mut self,
        f: &Fusion,
        skip: Option<&[f32]>,
        x: &[f32],
        sh: usize,
        sw: usize,
    ) -> Vec<f32> {
        let mut acc = x.to_vec();
        if let (Some(r1), Some(sk)) = (&f.r1, skip) {
            let t = self.resnet::<MODE>(r1, sk, sh, sw);
            for (a, bb) in acc.iter_mut().zip(t.iter()) {
                *a += bb;
            }
        }
        acc = self.resnet::<MODE>(&f.r2, &acc, sh, sw);
        let y = self.deconv_map::<MODE>(&f.deconv, &acc, sh, sw);
        self.lin_map::<MODE>(&f.out, &y)
    }

    fn head<const MODE: u8>(
        &mut self,
        h0: &Layer,
        h1: &Layer,
        h2: &Layer,
        h4: &Layer,
        x: &[f32],
        sh: usize,
        sw: usize,
    ) -> Vec<f32> {
        let t = self.conv_map::<MODE>(h0, x, sh, sw);
        let t = self.deconv_map::<MODE>(h1, &t, sh, sw);
        let mut t = self.conv_map::<MODE>(h2, &t, sh * 2, sw * 2);
        for v in t.iter_mut() {
            *v = v.max(0.0);
        }
        let mut t = self.lin_map::<MODE>(h4, &t);
        for v in t.iter_mut() {
            *v = v.max(0.0);
        }
        t
    }
}
