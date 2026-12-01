use depth_pro::{Model, WEIGHTS};

fn read_ppm(path: &str) -> Option<(Vec<u8>, usize, usize)> {
    let b = if path == "-" {
        use std::io::Read;
        let mut v = Vec::new();
        std::io::stdin().read_to_end(&mut v).ok()?;
        v
    } else {
        std::fs::read(path).ok()?
    };
    let mut i = 0;
    let mut next = || {
        while i < b.len() && (b[i] as char).is_ascii_whitespace() {
            i += 1;
        }
        let s = i;
        while i < b.len() && !(b[i] as char).is_ascii_whitespace() {
            i += 1;
        }
        std::str::from_utf8(&b[s..i]).ok().map(|t| t.to_string())
    };
    if next()?.trim() != "P6" {
        return None;
    }
    let w: usize = next()?.parse().ok()?;
    let h: usize = next()?.parse().ok()?;
    let max: usize = next()?.parse().ok()?;
    if max != 255 {
        return None;
    }
    i += 1;
    Some((b[i..].to_vec(), w, h))
}

fn write_pgm(path: &str, d: &[f32], w: usize, h: usize) -> std::io::Result<()> {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for v in d.iter() {
        mn = mn.min(*v);
        mx = mx.max(*v);
    }
    let span = (mx - mn).max(1e-9);
    let mut out = format!("P5\n{w} {h}\n255\n").into_bytes();
    out.reserve(d.len());
    for v in d.iter() {
        out.push((((v - mn) / span) * 255.0) as u8);
    }
    if path == "-" {
        use std::io::Write;
        std::io::stdout().write_all(&out)
    } else {
        std::fs::write(path, out)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: depth-pro <in.ppm> <out.pgm> [f_px]");
        std::process::exit(1);
    }
    let f_px: f32 = args.get(2).map(|s| s.parse().unwrap_or(0.0)).unwrap_or(0.0);
    let raw = args.get(3).map(|s| s == "--raw").unwrap_or(false);
    let mut model = Model::load(WEIGHTS).unwrap();
    model.tune();
    eprintln!("selected profile: {}", model.profile);
    let Some((rgb, w, h)) = read_ppm(&args[0]) else {
        eprintln!("failed to read {}", args[0]);
        std::process::exit(1);
    };
    let t0 = std::time::Instant::now();
    let depth = model.infer(&rgb, w, h, f_px);
    eprintln!("infer: {:.2?} ({}x{})", t0.elapsed(), w, h);
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for v in depth.iter() {
        mn = mn.min(*v);
        mx = mx.max(*v);
    }
    eprintln!(
        "{}: min={mn:.5} max={mx:.5}",
        if f_px > 0.0 {
            "depth (m)"
        } else {
            "inverse depth"
        }
    );
    if raw {
        let mut out = Vec::with_capacity(depth.len() * 4);
        for v in depth.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&args[1], out).unwrap();
        return;
    }
    write_pgm(&args[1], &depth, w, h).unwrap();
}
