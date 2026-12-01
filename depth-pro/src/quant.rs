use crate::ckpt::{Checkpoint, STResult};
use fearless_simd::SimdBase;
use fearless_simd::i8x16;

pub fn quant_rows(
    src: &[f32],
    src_stride: usize,
    dst: &mut [i8],
    dst_stride: usize,
    scales: &mut [f32],
    rows: usize,
    n: usize,
) {
    if rows == 0 {
        return;
    }
    fearless_simd::dispatch!(
        fearless_simd::Level::new(),
        simd => quant_rows_s(simd, src, src_stride, dst, dst_stride, scales, rows, n)
    );
}

fn quant_rows_s<S: fearless_simd::Simd>(
    simd: S,
    src: &[f32],
    src_stride: usize,
    dst: &mut [i8],
    dst_stride: usize,
    scales: &mut [f32],
    rows: usize,
    n: usize,
) {
    use fearless_simd::f32x4;
    for r in 0..rows {
        let s = &src[r * src_stride..r * src_stride + n];
        let d = &mut dst[r * dst_stride..r * dst_stride + n];
        let mut mv = simd.splat_f32x4(0.0);
        let mut c = 0;
        while c + 4 <= n {
            mv = simd.max_f32x4(mv, simd.abs_f32x4(f32x4::from_slice(simd, &s[c..c + 4])));
            c += 4;
        }
        let a = mv.to_array();
        let mut mx = a[0];
        for t in a.iter().skip(1) {
            if *t > mx {
                mx = *t;
            }
        }
        while c < n {
            let v = s[c].abs();
            if v > mx {
                mx = v;
            }
            c += 1;
        }
        if mx <= 0.0 {
            d.fill(0);
            scales[r] = 0.0;
            continue;
        }
        let inv = 127.0 / mx;
        scales[r] = mx * (1.0 / 127.0);
        let mut c = 0;
        while c + 4 <= n {
            for t in 0..4 {
                d[c + t] = (s[c + t] * inv).round() as i8;
            }
            c += 4;
        }
        while c < n {
            d[c] = (s[c] * inv).round() as i8;
            c += 1;
        }
    }
}

pub fn quant_cols(
    src: &[f32],
    src_stride: usize,
    dst: &mut [i8],
    scales: &mut [f32],
    rows: usize,
    n: usize,
) {
    for c in 0..n {
        let mut mx = 0.0f32;
        for r in 0..rows {
            let a = src[r * src_stride + c].abs();
            if a > mx {
                mx = a;
            }
        }
        if mx <= 0.0 {
            scales[c] = 0.0;
            for r in 0..rows {
                dst[c * rows + r] = 0;
            }
            continue;
        }
        let inv = 127.0 / mx;
        scales[c] = mx * (1.0 / 127.0);
        for r in 0..rows {
            dst[c * rows + r] = (src[r * src_stride + c] * inv).round() as i8;
        }
    }
}

#[inline(always)]
fn dot(a: &[i8], b: &[i8], k: usize) -> i32 {
    let mut s = 0i32;
    for l in 0..k {
        s += (a[l] as i32) * (b[l] as i32);
    }
    s
}

#[inline(always)]
fn dot3(a: &[i8], b0: &[i8], b1: &[i8], b2: &[i8], k: usize) -> (i32, i32, i32) {
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    for l in 0..k {
        let av = a[l] as i32;
        s0 += av * b0[l] as i32;
        s1 += av * b1[l] as i32;
        s2 += av * b2[l] as i32;
    }
    (s0, s1, s2)
}

#[inline(always)]
fn put_row3<const ACC: bool>(
    o: &mut [f32],
    a: &[i8],
    sa: f32,
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    w0: f32,
    w1: f32,
    w2: f32,
    k: usize,
    j: usize,
) {
    let (d0, d1, d2) = dot3(a, b0, b1, b2, k);
    put3::<ACC>(
        &mut o[j..j + 3],
        sa * w0 * d0 as f32,
        sa * w1 * d1 as f32,
        sa * w2 * d2 as f32,
    );
}

#[inline(always)]
fn dot1x3s<S: fearless_simd::Simd>(
    simd: S,
    a0: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    k: usize,
) -> [i32; 3] {
    let mut s0 = simd.splat_i32x4(0);
    let mut s1 = s0;
    let mut s2 = s0;
    let mut l = 0;
    while l + 16 <= k {
        let va0 = i8x16::from_slice(simd, &a0[l..l + 16]);
        let vb0 = i8x16::from_slice(simd, &b0[l..l + 16]);
        let vb1 = i8x16::from_slice(simd, &b1[l..l + 16]);
        let vb2 = i8x16::from_slice(simd, &b2[l..l + 16]);
        let (x, y) = simd.widening_mul_i8x16(va0, vb0);
        s0 = acc(simd, s0, x, y);
        let (x, y) = simd.widening_mul_i8x16(va0, vb1);
        s1 = acc(simd, s1, x, y);
        let (x, y) = simd.widening_mul_i8x16(va0, vb2);
        s2 = acc(simd, s2, x, y);
        l += 16;
    }
    let mut r = [s0.reduce_sum(), s1.reduce_sum(), s2.reduce_sum()];
    while l < k {
        let v0 = a0[l] as i32;
        r[0] += v0 * b0[l] as i32;
        r[1] += v0 * b1[l] as i32;
        r[2] += v0 * b2[l] as i32;
        l += 1;
    }
    r
}

#[inline(always)]
fn dot3x3s<S: fearless_simd::Simd>(
    simd: S,
    a0: &[i8],
    a1: &[i8],
    a2: &[i8],
    b0: &[i8],
    b1: &[i8],
    b2: &[i8],
    k: usize,
) -> [i32; 9] {
    let mut s0 = simd.splat_i32x4(0);
    let mut s1 = s0;
    let mut s2 = s0;
    let mut s3 = s0;
    let mut s4 = s0;
    let mut s5 = s0;
    let mut s6 = s0;
    let mut s7 = s0;
    let mut s8 = s0;
    let mut l = 0;
    while l + 16 <= k {
        let (a0l, a0h) = simd.widen_i8x16(i8x16::from_slice(simd, &a0[l..l + 16]));
        let (a1l, a1h) = simd.widen_i8x16(i8x16::from_slice(simd, &a1[l..l + 16]));
        let (a2l, a2h) = simd.widen_i8x16(i8x16::from_slice(simd, &a2[l..l + 16]));
        let (b0l, b0h) = simd.widen_i8x16(i8x16::from_slice(simd, &b0[l..l + 16]));
        let (b1l, b1h) = simd.widen_i8x16(i8x16::from_slice(simd, &b1[l..l + 16]));
        let (b2l, b2h) = simd.widen_i8x16(i8x16::from_slice(simd, &b2[l..l + 16]));
        s0 = accp(simd, s0, a0l, a0h, b0l, b0h);
        s1 = accp(simd, s1, a0l, a0h, b1l, b1h);
        s2 = accp(simd, s2, a0l, a0h, b2l, b2h);
        s3 = accp(simd, s3, a1l, a1h, b0l, b0h);
        s4 = accp(simd, s4, a1l, a1h, b1l, b1h);
        s5 = accp(simd, s5, a1l, a1h, b2l, b2h);
        s6 = accp(simd, s6, a2l, a2h, b0l, b0h);
        s7 = accp(simd, s7, a2l, a2h, b1l, b1h);
        s8 = accp(simd, s8, a2l, a2h, b2l, b2h);
        l += 16;
    }
    let mut r = [
        s0.reduce_sum(),
        s1.reduce_sum(),
        s2.reduce_sum(),
        s3.reduce_sum(),
        s4.reduce_sum(),
        s5.reduce_sum(),
        s6.reduce_sum(),
        s7.reduce_sum(),
        s8.reduce_sum(),
    ];
    while l < k {
        let x0 = b0[l] as i32;
        let x1 = b1[l] as i32;
        let x2 = b2[l] as i32;
        let v0 = a0[l] as i32;
        let v1 = a1[l] as i32;
        let v2 = a2[l] as i32;
        r[0] += v0 * x0;
        r[1] += v0 * x1;
        r[2] += v0 * x2;
        r[3] += v1 * x0;
        r[4] += v1 * x1;
        r[5] += v1 * x2;
        r[6] += v2 * x0;
        r[7] += v2 * x1;
        r[8] += v2 * x2;
        l += 1;
    }
    r
}

#[inline(always)]
fn acc<S: fearless_simd::Simd>(
    simd: S,
    s: fearless_simd::i32x4<S>,
    x: fearless_simd::i16x8<S>,
    y: fearless_simd::i16x8<S>,
) -> fearless_simd::i32x4<S> {
    let (lo, hi) = simd.widen_i16x8(simd.add_i16x8(x, y));
    simd.add_i32x4(simd.add_i32x4(s, lo), hi)
}

#[inline(always)]
fn accp<S: fearless_simd::Simd>(
    simd: S,
    s: fearless_simd::i32x4<S>,
    al: fearless_simd::i16x8<S>,
    ah: fearless_simd::i16x8<S>,
    bl: fearless_simd::i16x8<S>,
    bh: fearless_simd::i16x8<S>,
) -> fearless_simd::i32x4<S> {
    let p = simd.add_i16x8(simd.mul_i16x8(al, bl), simd.mul_i16x8(ah, bh));
    let (lo, hi) = simd.widen_i16x8(p);
    simd.add_i32x4(simd.add_i32x4(s, lo), hi)
}

#[inline(always)]
fn put<const ACC: bool>(o: &mut [f32], v: f32) {
    if ACC {
        o[0] += v;
    } else {
        o[0] = v;
    }
}

#[inline(always)]
fn put3<const ACC: bool>(o: &mut [f32], v0: f32, v1: f32, v2: f32) {
    let d = &mut o[..3];
    if ACC {
        d[0] += v0;
        d[1] += v1;
        d[2] += v2;
    } else {
        d[0] = v0;
        d[1] = v1;
        d[2] = v2;
    }
}

pub fn gemm<const ACC: bool, const MODE: u8>(
    a: &[i8],
    a_stride: usize,
    a_scale: &[f32],
    m: usize,
    w: &[i8],
    w_scale: &[f32],
    n: usize,
    k: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if MODE == 2 {
        fearless_simd::dispatch!(
            fearless_simd::Level::new(),
            simd => gemm_s::<ACC, _>(simd, a, a_stride, a_scale, m, w, w_scale, n, k, out, out_stride)
        );
        return;
    }
    gemm_nb::<ACC>(
        a,
        a_stride,
        a_scale,
        m,
        w,
        w_scale,
        n,
        k,
        out,
        out_stride,
        if MODE == 1 { 1 } else { 3 },
    );
}

fn gemm_s<const ACC: bool, S: fearless_simd::Simd>(
    simd: S,
    a: &[i8],
    a_stride: usize,
    a_scale: &[f32],
    m: usize,
    w: &[i8],
    w_scale: &[f32],
    n: usize,
    k: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    const JB: usize = 96;
    let mut j0 = 0;
    while j0 < n {
        let jend = if j0 + JB > n { n } else { j0 + JB };
        let mut i = 0;
        while i + 3 <= m {
            let a0 = &a[i * a_stride..i * a_stride + k];
            let a1 = &a[(i + 1) * a_stride..(i + 1) * a_stride + k];
            let a2 = &a[(i + 2) * a_stride..(i + 2) * a_stride + k];
            let s0 = a_scale[i];
            let s1 = a_scale[i + 1];
            let s2 = a_scale[i + 2];
            let mut j = j0;
            while j + 3 <= jend {
                let b0 = &w[j * k..j * k + k];
                let b1 = &w[(j + 1) * k..(j + 1) * k + k];
                let b2 = &w[(j + 2) * k..(j + 2) * k + k];
                let w0 = w_scale[j];
                let w1 = w_scale[j + 1];
                let w2 = w_scale[j + 2];
                let g = dot3x3s(simd, a0, a1, a2, b0, b1, b2, k);
                put3::<ACC>(
                    &mut out[i * out_stride + j..],
                    s0 * w0 * g[0] as f32,
                    s0 * w1 * g[1] as f32,
                    s0 * w2 * g[2] as f32,
                );
                put3::<ACC>(
                    &mut out[(i + 1) * out_stride + j..],
                    s1 * w0 * g[3] as f32,
                    s1 * w1 * g[4] as f32,
                    s1 * w2 * g[5] as f32,
                );
                put3::<ACC>(
                    &mut out[(i + 2) * out_stride + j..],
                    s2 * w0 * g[6] as f32,
                    s2 * w1 * g[7] as f32,
                    s2 * w2 * g[8] as f32,
                );
                j += 3;
            }
            while j < jend {
                let b0 = &w[j * k..j * k + k];
                let wv = w_scale[j];
                put::<ACC>(
                    &mut out[i * out_stride + j..],
                    s0 * wv * dot(a0, b0, k) as f32,
                );
                put::<ACC>(
                    &mut out[(i + 1) * out_stride + j..],
                    s1 * wv * dot(a1, b0, k) as f32,
                );
                put::<ACC>(
                    &mut out[(i + 2) * out_stride + j..],
                    s2 * wv * dot(a2, b0, k) as f32,
                );
                j += 1;
            }
            i += 3;
        }
        while i < m {
            let ar = &a[i * a_stride..i * a_stride + k];
            let sa = a_scale[i];
            let mut j = j0;
            while j + 3 <= jend {
                let b0 = &w[j * k..j * k + k];
                let b1 = &w[(j + 1) * k..(j + 1) * k + k];
                let b2 = &w[(j + 2) * k..(j + 2) * k + k];
                let g = dot1x3s(simd, ar, b0, b1, b2, k);
                let orow = &mut out[i * out_stride + j..];
                put3::<ACC>(
                    orow,
                    sa * w_scale[j] * g[0] as f32,
                    sa * w_scale[j + 1] * g[1] as f32,
                    sa * w_scale[j + 2] * g[2] as f32,
                );
                j += 3;
            }
            while j < jend {
                let v = sa * w_scale[j] * dot(ar, &w[j * k..j * k + k], k) as f32;
                put::<ACC>(&mut out[i * out_stride + j..], v);
                j += 1;
            }
            i += 1;
        }
        j0 += JB;
    }
}

#[inline(never)]
fn gemm_nb<const ACC: bool>(
    a: &[i8],
    a_stride: usize,
    a_scale: &[f32],
    m: usize,
    w: &[i8],
    w_scale: &[f32],
    n: usize,
    k: usize,
    out: &mut [f32],
    out_stride: usize,
    nb: usize,
) {
    let mut i = 0;
    while i + 8 <= m {
        let base = i * out_stride;
        let (r0, rest) = out[base..].split_at_mut(out_stride);
        let (r1, rest) = rest.split_at_mut(out_stride);
        let (r2, rest) = rest.split_at_mut(out_stride);
        let (r3, rest) = rest.split_at_mut(out_stride);
        let (r4, rest) = rest.split_at_mut(out_stride);
        let (r5, rest) = rest.split_at_mut(out_stride);
        let (r6, rest) = rest.split_at_mut(out_stride);
        let (r7, _) = rest.split_at_mut(out_stride);
        let a0 = &a[i * a_stride..i * a_stride + k];
        let a1 = &a[(i + 1) * a_stride..(i + 1) * a_stride + k];
        let a2 = &a[(i + 2) * a_stride..(i + 2) * a_stride + k];
        let a3 = &a[(i + 3) * a_stride..(i + 3) * a_stride + k];
        let a4 = &a[(i + 4) * a_stride..(i + 4) * a_stride + k];
        let a5 = &a[(i + 5) * a_stride..(i + 5) * a_stride + k];
        let a6 = &a[(i + 6) * a_stride..(i + 6) * a_stride + k];
        let a7 = &a[(i + 7) * a_stride..(i + 7) * a_stride + k];
        let s0 = a_scale[i];
        let s1 = a_scale[i + 1];
        let s2 = a_scale[i + 2];
        let s3 = a_scale[i + 3];
        let s4 = a_scale[i + 4];
        let s5 = a_scale[i + 5];
        let s6 = a_scale[i + 6];
        let s7 = a_scale[i + 7];
        let mut j = 0;
        if nb == 3 {
            while j + 3 <= n {
                let b0 = &w[j * k..j * k + k];
                let b1 = &w[(j + 1) * k..(j + 1) * k + k];
                let b2 = &w[(j + 2) * k..(j + 2) * k + k];
                let w0 = w_scale[j];
                let w1 = w_scale[j + 1];
                let w2 = w_scale[j + 2];
                put_row3::<ACC>(r0, a0, s0, b0, b1, b2, w0, w1, w2, k, j);
                put_row3::<ACC>(r1, a1, s1, b0, b1, b2, w0, w1, w2, k, j);
                put_row3::<ACC>(r2, a2, s2, b0, b1, b2, w0, w1, w2, k, j);
                put_row3::<ACC>(r3, a3, s3, b0, b1, b2, w0, w1, w2, k, j);
                put_row3::<ACC>(r4, a4, s4, b0, b1, b2, w0, w1, w2, k, j);
                put_row3::<ACC>(r5, a5, s5, b0, b1, b2, w0, w1, w2, k, j);
                put_row3::<ACC>(r6, a6, s6, b0, b1, b2, w0, w1, w2, k, j);
                put_row3::<ACC>(r7, a7, s7, b0, b1, b2, w0, w1, w2, k, j);
                j += 3;
            }
        }
        while j < n {
            let b0 = &w[j * k..j * k + k];
            let w0 = w_scale[j];
            put::<ACC>(&mut r0[j..], s0 * w0 * dot(a0, b0, k) as f32);
            put::<ACC>(&mut r1[j..], s1 * w0 * dot(a1, b0, k) as f32);
            put::<ACC>(&mut r2[j..], s2 * w0 * dot(a2, b0, k) as f32);
            put::<ACC>(&mut r3[j..], s3 * w0 * dot(a3, b0, k) as f32);
            put::<ACC>(&mut r4[j..], s4 * w0 * dot(a4, b0, k) as f32);
            put::<ACC>(&mut r5[j..], s5 * w0 * dot(a5, b0, k) as f32);
            put::<ACC>(&mut r6[j..], s6 * w0 * dot(a6, b0, k) as f32);
            put::<ACC>(&mut r7[j..], s7 * w0 * dot(a7, b0, k) as f32);
            j += 1;
        }
        i += 8;
    }
    while i < m {
        let ar = &a[i * a_stride..i * a_stride + k];
        let sa = a_scale[i];
        let orow = &mut out[i * out_stride..i * out_stride + n];
        for j in 0..n {
            let v = sa * w_scale[j] * dot(ar, &w[j * k..j * k + k], k) as f32;
            if ACC {
                orow[j] += v;
            } else {
                orow[j] = v;
            }
        }
        i += 1;
    }
}

pub struct QMat {
    pub w: Vec<i8>,
    pub s: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

impl QMat {
    pub fn load(ckpt: &Checkpoint, name: &str) -> STResult<Self> {
        let (w, shape) = ckpt.i8(format!("{name}.w"))?;
        let (s, _) = ckpt.f32(format!("{name}.scale"))?;
        Ok(Self {
            w,
            s,
            n: shape[0],
            k: shape[1],
        })
    }

    pub fn run<const MODE: u8>(
        &self,
        a: &[i8],
        a_stride: usize,
        a_scale: &[f32],
        m: usize,
        out: &mut [f32],
        out_stride: usize,
        acc: bool,
    ) {
        if acc {
            gemm::<true, MODE>(
                a, a_stride, a_scale, m, &self.w, &self.s, self.n, self.k, out, out_stride,
            );
        } else {
            gemm::<false, MODE>(
                a, a_stride, a_scale, m, &self.w, &self.s, self.n, self.k, out, out_stride,
            );
        }
    }
}
