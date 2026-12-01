pub const LN_EPS: f32 = 1e-5;
pub const HEAD_DIM: usize = 64;
pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Lin,
    Conv,
    ConvS2,
    Deconv,
    Patch,
}

#[derive(Clone, Copy)]
pub struct Op {
    pub kind: Kind,
    pub kh: usize,
    pub kw: usize,
}

impl Op {
    pub fn lin() -> Self {
        Self {
            kind: Kind::Lin,
            kh: 1,
            kw: 1,
        }
    }

    pub fn out_shape(&self, sh: usize, sw: usize) -> (usize, usize) {
        match self.kind {
            Kind::Lin => (sh, sw),
            Kind::Conv => (
                sh + 2 * (self.kh / 2) - self.kh + 1,
                sw + 2 * (self.kw / 2) - self.kw + 1,
            ),
            Kind::ConvS2 | Kind::Patch => {
                let s = if self.kind == Kind::ConvS2 {
                    2
                } else {
                    self.kh
                };
                let p = if self.kind == Kind::ConvS2 {
                    self.kh / 2
                } else {
                    0
                };
                (
                    (sh + 2 * p - self.kh) / s + 1,
                    (sw + 2 * p - self.kw) / s + 1,
                )
            }
            Kind::Deconv => (sh * self.kh, sw * self.kw),
        }
    }
}

pub struct Cfg {
    pub embed: usize,
    pub depth: usize,
    pub reg: usize,
    pub patch: usize,
    pub mlp_hidden: usize,
    pub swiglu: bool,
    pub dims_reassemble: [usize; 4],
    pub dim_decoder: usize,
    pub tap_blocks: [usize; 4],
}

impl Cfg {
    pub fn parse(s: &str) -> Option<Self> {
        let mut ra = [0usize; 4];
        let mut taps = [0usize; 4];
        let mut embed = 0;
        let mut depth = 0;
        let mut reg = 0;
        let mut patch = 16;
        let mut mlp = 0;
        let mut dim_decoder = 0;
        let mut swiglu = false;
        for tok in s.split_whitespace() {
            let Some((k, v)) = tok.split_once('=') else {
                continue;
            };
            match k {
                "E" => embed = v.parse().unwrap_or(0),
                "D" => depth = v.parse().unwrap_or(0),
                "R" => reg = v.parse().unwrap_or(0),
                "P" => patch = v.parse().unwrap_or(16),
                "M" => mlp = v.parse().unwrap_or(0),
                "A" => swiglu = v == "swiglu",
                "J" => dim_decoder = v.parse().unwrap_or(0),
                "I" | "T" => {
                    let dst = if k == "I" { &mut ra } else { &mut taps };
                    for (i, n) in v.split(',').enumerate().take(4) {
                        dst[i] = n.parse().unwrap_or(0);
                    }
                }
                _ => {}
            }
        }
        if embed == 0 || depth == 0 || mlp == 0 || dim_decoder == 0 {
            return None;
        }
        Some(Self {
            embed,
            depth,
            reg,
            patch,
            mlp_hidden: mlp,
            swiglu,
            dims_reassemble: ra,
            dim_decoder,
            tap_blocks: taps,
        })
    }
}

pub fn parse_op(s: &str) -> Option<Op> {
    let mut it = s.split(',');
    let kind = match it.next()? {
        "0" => Kind::Lin,
        "1" => Kind::Conv,
        "2" => Kind::ConvS2,
        "3" => Kind::Deconv,
        "4" => Kind::Patch,
        _ => return None,
    };
    let kh = it.next().and_then(|v| v.parse().ok()).unwrap_or(1);
    let kw = it.next().and_then(|v| v.parse().ok()).unwrap_or(kh);
    Some(Op { kind, kh, kw })
}
