use crate::global::LN_EPS;
use fearless_simd::{Bytes, Simd, SimdBase, f32x4};

static LOG2E: f32 = 1.0 / std::f32::consts::LN_2;
static LN2_HI: f32 = f32::from_bits(std::f32::consts::LN_2.to_bits() & !0x1F);
static LN2_LO: f32 = std::f32::consts::LN_2 - LN2_HI;
static MAGIC: f32 = 12_582_912.0;

pub fn fast_exp(x: f32) -> f32 {
    let z = x * LOG2E;
    let n = (z + MAGIC) - MAGIC;
    let r = x - n * LN2_HI - n * LN2_LO;
    let mut p = 1.0 / 5040.0;
    p = r.mul_add(p, 1.0 / 720.0);
    p = r.mul_add(p, 1.0 / 120.0);
    p = r.mul_add(p, 1.0 / 24.0);
    p = r.mul_add(p, 1.0 / 6.0);
    p = r.mul_add(p, 0.5);
    p = r.mul_add(p, 1.0);
    p = r.mul_add(p, 1.0);
    let ni = (n as i32).clamp(-126, 127);
    p * f32::from_bits(((ni + 127) as u32) << 23)
}

fn fast_exp4<S: Simd>(simd: S, v: f32x4<S>) -> f32x4<S> {
    let z = simd.mul_f32x4(v, simd.splat_f32x4(LOG2E));
    let n = simd.sub_f32x4(
        simd.add_f32x4(z, simd.splat_f32x4(MAGIC)),
        simd.splat_f32x4(MAGIC),
    );
    let n = simd.min_f32x4(
        simd.max_f32x4(n, simd.splat_f32x4(-126.0)),
        simd.splat_f32x4(127.0),
    );
    let r = simd.sub_f32x4(
        simd.sub_f32x4(v, simd.mul_f32x4(n, simd.splat_f32x4(LN2_HI))),
        simd.mul_f32x4(n, simd.splat_f32x4(LN2_LO)),
    );
    let mut p = simd.splat_f32x4(1.0 / 5040.0);
    p = simd.mul_add_f32x4(r, p, simd.splat_f32x4(1.0 / 720.0));
    p = simd.mul_add_f32x4(r, p, simd.splat_f32x4(1.0 / 120.0));
    p = simd.mul_add_f32x4(r, p, simd.splat_f32x4(1.0 / 24.0));
    p = simd.mul_add_f32x4(r, p, simd.splat_f32x4(1.0 / 6.0));
    p = simd.mul_add_f32x4(r, p, simd.splat_f32x4(0.5));
    p = simd.mul_add_f32x4(r, p, simd.splat_f32x4(1.0));
    p = simd.mul_add_f32x4(r, p, simd.splat_f32x4(1.0));
    let ni = simd.cvt_i32_f32x4(n);
    let bits = simd.shl_i32x4(simd.add_i32x4(ni, simd.splat_i32x4(127)), 23);
    simd.mul_f32x4(p, bits.bitcast())
}

pub fn softmax_rows(data: &mut [f32], n: usize) {
    if n == 0 || data.is_empty() {
        return;
    }
    fearless_simd::dispatch!(
        fearless_simd::Level::new(),
        simd => softmax_rows_s(simd, data, n)
    );
}

fn softmax_rows_s<S: Simd>(simd: S, data: &mut [f32], n: usize) {
    for row in data.chunks_exact_mut(n) {
        let mut mv = simd.splat_f32x4(f32::NEG_INFINITY);
        let mut c = 0;
        while c + 4 <= n {
            mv = simd.max_f32x4(mv, f32x4::from_slice(simd, &row[c..c + 4]));
            c += 4;
        }
        let a = mv.to_array();
        let mut mx = a[0].max(a[1]).max(a[2]).max(a[3]);
        for v in row[c..].iter() {
            mx = mx.max(*v);
        }
        let mut sum4 = simd.splat_f32x4(0.0);
        let mut c = 0;
        while c + 4 <= n {
            let x = f32x4::from_slice(simd, &row[c..c + 4]);
            let e = fast_exp4(simd, simd.sub_f32x4(x, simd.splat_f32x4(mx)));
            row[c..c + 4].copy_from_slice(&e.to_array());
            sum4 = simd.add_f32x4(sum4, e);
            c += 4;
        }
        let a = sum4.to_array();
        let mut sum = (a[0] + a[1]) + (a[2] + a[3]);
        for v in row[c..].iter_mut() {
            let e = fast_exp(*v - mx);
            *v = e;
            sum += e;
        }
        let inv = simd.splat_f32x4(1.0 / sum);
        let mut c = 0;
        while c + 4 <= n {
            let x = f32x4::from_slice(simd, &row[c..c + 4]);
            let o = simd.mul_f32x4(x, inv);
            row[c..c + 4].copy_from_slice(&o.to_array());
            c += 4;
        }
        let invs = 1.0 / sum;
        for v in row[c..].iter_mut() {
            *v *= invs;
        }
    }
}

pub fn gelu_rows(data: &mut [f32]) {
    fearless_simd::dispatch!(
        fearless_simd::Level::new(),
        simd => gelu_rows_s(simd, data)
    );
}

fn gelu_rows_s<S: Simd>(simd: S, data: &mut [f32]) {
    {
        let mut c = 0;
        while c + 4 <= data.len() {
            let x = f32x4::from_slice(simd, &data[c..c + 4]);
            let u = simd.mul_f32x4(x, x);
            let t = simd.mul_f32x4(
                simd.mul_add_f32x4(u, simd.splat_f32x4(0.044715), simd.splat_f32x4(1.0)),
                x,
            );
            let z = simd.mul_f32x4(t, simd.splat_f32x4(0.7978845608));
            let z = simd.min_f32x4(
                simd.max_f32x4(z, simd.splat_f32x4(-15.0)),
                simd.splat_f32x4(15.0),
            );
            let e = fast_exp4(simd, simd.mul_f32x4(z, simd.splat_f32x4(2.0)));
            let d = simd.add_f32x4(e, simd.splat_f32x4(1.0));
            let o = simd.mul_f32x4(x, simd.div_f32x4(e, d));
            data[c..c + 4].copy_from_slice(&o.to_array());
            c += 4;
        }
        for v in data[c..].iter_mut() {
            let t = *v * (1.0 + 0.044715 * *v * *v);
            let e = fast_exp(1.5957691216 * t.clamp(-15.0, 15.0));
            *v = *v * e / (e + 1.0);
        }
    }
}

pub fn silu_mul(data: &mut [f32], act: usize) {
    fearless_simd::dispatch!(
        fearless_simd::Level::new(),
        simd => silu_mul_s(simd, data, act)
    );
}

fn silu_mul_s<S: Simd>(simd: S, data: &mut [f32], act: usize) {
    for row in data.chunks_exact_mut(2 * act) {
        let (h, g) = row.split_at_mut(act);
        let mut c = 0;
        while c + 4 <= act {
            let x = f32x4::from_slice(simd, &h[c..c + 4]);
            let e = fast_exp4(simd, simd.mul_f32x4(x, simd.splat_f32x4(-1.0)));
            let d = simd.add_f32x4(simd.splat_f32x4(1.0), e);
            let gv = f32x4::from_slice(simd, &g[c..c + 4]);
            let o = simd.mul_f32x4(x, simd.div_f32x4(gv, d));
            h[c..c + 4].copy_from_slice(&o.to_array());
            c += 4;
        }
        for c in c..act {
            h[c] = h[c] / (1.0 + fast_exp(-h[c])) * g[c];
        }
    }
}

pub fn acc_bias_gamma(dst: &mut [f32], src: &[f32], bias: &[f32], gamma: &[f32], dim: usize) {
    fearless_simd::dispatch!(
        fearless_simd::Level::new(),
        simd => acc_bias_gamma_s(simd, dst, src, bias, gamma, dim)
    );
}

fn acc_bias_gamma_s<S: Simd>(
    simd: S,
    dst: &mut [f32],
    src: &[f32],
    bias: &[f32],
    gamma: &[f32],
    dim: usize,
) {
    for (drow, srow) in dst.chunks_exact_mut(dim).zip(src.chunks_exact(dim)) {
        let mut c = 0;
        while c + 4 <= dim {
            let s = f32x4::from_slice(simd, &srow[c..c + 4]);
            let b = f32x4::from_slice(simd, &bias[c..c + 4]);
            let g = f32x4::from_slice(simd, &gamma[c..c + 4]);
            let d = f32x4::from_slice(simd, &drow[c..c + 4]);
            let o = simd.mul_add_f32x4(simd.add_f32x4(s, b), g, d);
            drow[c..c + 4].copy_from_slice(&o.to_array());
            c += 4;
        }
        for c in c..dim {
            drow[c] += (srow[c] + bias[c]) * gamma[c];
        }
    }
}

pub fn add_bias_rows(dst: &mut [f32], bias: &[f32], dim: usize) {
    fearless_simd::dispatch!(
        fearless_simd::Level::new(),
        simd => add_bias_rows_s(simd, dst, bias, dim)
    );
}

fn add_bias_rows_s<S: Simd>(simd: S, dst: &mut [f32], bias: &[f32], dim: usize) {
    for row in dst.chunks_exact_mut(dim) {
        let mut c = 0;
        while c + 4 <= dim {
            let v = f32x4::from_slice(simd, &row[c..c + 4]);
            let b = f32x4::from_slice(simd, &bias[c..c + 4]);
            let o = simd.add_f32x4(v, b);
            row[c..c + 4].copy_from_slice(&o.to_array());
            c += 4;
        }
        for c in c..dim {
            row[c] += bias[c];
        }
    }
}

pub fn ln_rows(
    w: &[f32],
    b: &[f32],
    src: &[f32],
    dst: &mut [f32],
    start: usize,
    end: usize,
    dim: usize,
) {
    if start >= end {
        return;
    }
    fearless_simd::dispatch!(
        fearless_simd::Level::new(),
        simd => ln_rows_s(simd, w, b, src, dst, start, end, dim)
    );
}

fn ln_rows_s<S: fearless_simd::Simd>(
    simd: S,
    w: &[f32],
    b: &[f32],
    src: &[f32],
    dst: &mut [f32],
    start: usize,
    end: usize,
    d: usize,
) {
    use fearless_simd::f32x4;
    let zero = simd.splat_f32x4(0.0);
    for r in start..end {
        let base = r * d;
        let row = &src[base..base + d];
        let out = &mut dst[base..base + d];
        let mut acc = zero;
        let mut c = 0;
        while c + 4 <= d {
            acc = simd.add_f32x4(acc, f32x4::from_slice(simd, &row[c..c + 4]));
            c += 4;
        }
        let a = acc.to_array();
        let tail = row[c..].iter().sum::<f32>();
        let mean = ((a[0] + a[1]) + (a[2] + a[3]) + tail) / d as f32;
        let mv = simd.splat_f32x4(mean);
        let mut acc = zero;
        let mut c = 0;
        while c + 4 <= d {
            let dv = simd.sub_f32x4(f32x4::from_slice(simd, &row[c..c + 4]), mv);
            acc = simd.mul_add_f32x4(dv, dv, acc);
            c += 4;
        }
        let v = acc.to_array();
        let tail = row[c..]
            .iter()
            .map(|t| {
                let dv = t - mean;
                dv * dv
            })
            .sum::<f32>();
        let var = ((v[0] + v[1]) + (v[2] + v[3]) + tail) / d as f32;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        let iv = simd.splat_f32x4(inv);
        let mut i = 0;
        while i + 4 <= d {
            let rv = simd.sub_f32x4(f32x4::from_slice(simd, &row[i..i + 4]), mv);
            let wv = f32x4::from_slice(simd, &w[i..i + 4]);
            let bv = f32x4::from_slice(simd, &b[i..i + 4]);
            let o = simd.mul_add_f32x4(rv, simd.mul_f32x4(iv, wv), bv);
            out[i..i + 4].copy_from_slice(&o.to_array());
            i += 4;
        }
        while i < d {
            out[i] = (row[i] - mean) * inv * w[i] + b[i];
            i += 1;
        }
    }
}
