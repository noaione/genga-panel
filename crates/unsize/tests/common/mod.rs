//! deterministic test images: smoothed noise with a few hard edges, and a small
//! separable resampler to upscale them.
#![allow(dead_code)]

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u32(&mut self) -> u32 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    pub fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn below(&mut self, n: usize) -> usize {
        self.next_u32() as usize % n
    }
}

/// noise, one wrap-around box blur pass, then rectangles of flat grey.
pub fn page(w: usize, h: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut img: Vec<f32> = (0..w * h).map(|_| rng.unit()).collect();
    let src = img.clone();
    for y in 0..h {
        for x in 0..w {
            let at = |dx: usize, dy: usize| src[((y + dy) % h) * w + (x + dx) % w];
            img[y * w + x] = (at(0, 0) + at(1, 0) + at(w - 1, 0) + at(0, 1) + at(0, h - 1)) / 5.0;
        }
    }
    for _ in 0..12 {
        let (x0, y0) = (rng.below(w), rng.below(h));
        let (rw, rh) = (4 + rng.below(w / 4 + 1), 2 + rng.below(h / 4 + 1));
        let v = rng.unit();
        for y in y0..(y0 + rh).min(h) {
            for x in x0..(x0 + rw).min(w) {
                img[y * w + x] = v;
            }
        }
    }
    img
}

#[derive(Clone, Copy)]
pub enum Kernel {
    Bilinear,
    Bicubic,
}

fn weight(kernel: Kernel, x: f64) -> f64 {
    let x = x.abs();
    match kernel {
        Kernel::Bilinear => (1.0 - x).max(0.0),
        Kernel::Bicubic => {
            let a = -0.5;
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        }
    }
}

/// one resampling pass along an axis of `src_len` to `dst_len`, edges clamped.
/// upscaling only: no widening of the kernel.
fn taps(kernel: Kernel, src_len: usize, dst_len: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = src_len as f64 / dst_len as f64;
    let support = match kernel {
        Kernel::Bilinear => 1.0,
        Kernel::Bicubic => 2.0,
    };
    (0..dst_len)
        .map(|o| {
            let center = (o as f64 + 0.5) * scale;
            let lo = (center - support).floor() as isize;
            let hi = (center + support).ceil() as isize;
            let mut t: Vec<(usize, f64)> = (lo..hi)
                .map(|i| {
                    let w = weight(kernel, i as f64 + 0.5 - center);
                    (i.clamp(0, src_len as isize - 1) as usize, w)
                })
                .filter(|&(_, w)| w != 0.0)
                .collect();
            let total: f64 = t.iter().map(|&(_, w)| w).sum();
            t.iter_mut().for_each(|(_, w)| *w /= total);
            t.into_iter().map(|(i, w)| (i, w as f32)).collect()
        })
        .collect()
}

pub fn resize(img: &[f32], w: usize, h: usize, nw: usize, nh: usize, kernel: Kernel) -> Vec<f32> {
    let tx = taps(kernel, w, nw);
    let ty = taps(kernel, h, nh);
    // horizontal pass, then vertical
    let mut mid = vec![0f32; nw * h];
    for y in 0..h {
        for (x, t) in tx.iter().enumerate() {
            mid[y * nw + x] = t.iter().map(|&(i, wt)| img[y * w + i] * wt).sum();
        }
    }
    let mut out = vec![0f32; nw * nh];
    for (y, t) in ty.iter().enumerate() {
        for x in 0..nw {
            out[y * nw + x] = t.iter().map(|&(i, wt)| mid[i * nw + x] * wt).sum();
        }
    }
    out.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    out
}

pub struct Case {
    pub name: &'static str,
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<f32>,
}

/// the images the oracle constants in `oracle.rs` were taken from.
pub fn cases() -> Vec<Case> {
    let native = page(100, 80, 1);
    let src = page(72, 90, 2);
    let up = |name, w, h, k| Case {
        name,
        width: w,
        height: h,
        pixels: resize(&src, 72, 90, w, h, k),
    };
    let mut v = vec![
        Case {
            name: "native_100x80",
            width: 100,
            height: 80,
            pixels: native,
        },
        up("bicubic_72x90_to_130x160", 130, 160, Kernel::Bicubic),
        up("bilinear_72x90_to_130x160", 130, 160, Kernel::Bilinear),
        up("bicubic_72x90_to_96x97", 96, 97, Kernel::Bicubic),
    ];
    for (name, w, h) in [
        ("tiny_1x40", 1, 40),
        ("tiny_40x1", 40, 1),
        ("edge_25x25", 25, 25),
        ("edge_24x24", 24, 24),
        ("odd_31x45", 31, 45),
    ] {
        v.push(Case {
            name,
            width: w,
            height: h,
            pixels: page(w.max(1), h.max(1), 9),
        });
    }
    v
}
