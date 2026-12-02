//! Integer-only port of the page generator in tests/reference/gen_fixtures.py.

pub struct Lcg(u64);

impl Lcg {
    pub fn new(seed: u64) -> Self {
        Lcg(seed)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Interleaved pixels of a w x h page with `ch` channels.
pub fn scene(seed: u64, w: usize, h: usize, ch: usize) -> Vec<u8> {
    let mut rng = Lcg::new(seed);
    let mut g = vec![240i32; w * h];
    let fill = |g: &mut Vec<i32>, x: usize, y: usize, rw: usize, rh: usize, v: i32| {
        for yy in y..(y + rh).min(h) {
            for xx in x..(x + rw).min(w) {
                g[yy * w + xx] = v;
            }
        }
    };
    for _ in 0..70 {
        let (x, y) = (rng.next() as usize % w, rng.next() as usize % h);
        let rw = 1 + rng.next() as usize % (w / 3).max(1);
        let rh = 1 + rng.next() as usize % (h / 6).max(1);
        let v = (rng.next() % 150) as i32;
        fill(&mut g, x, y, rw, rh, v);
    }
    for _ in 0..120 {
        let (x, y) = (rng.next() as usize % w, rng.next() as usize % h);
        let rw = 1 + rng.next() as usize % w;
        let rh = 1 + rng.next() as usize % (h / 60).max(1);
        let v = (rng.next() % 120) as i32;
        fill(&mut g, x, y, rw, rh, v);
    }
    let mut out = Vec::with_capacity(w * h * ch);
    for y in 0..h {
        for x in 0..w {
            let t = ((x * 7 + y * 13) % 5) as i32 - 2;
            let v = (g[y * w + x] + t).clamp(0, 255);
            match ch {
                1 => out.push(v as u8),
                _ => {
                    out.push(v as u8);
                    out.push((v - v.min(((x + y) % 9) as i32)) as u8);
                    out.push((v + (x % 7) as i32).min(255) as u8);
                    if ch == 4 {
                        out.push(if (y / 16) % 7 == 3 {
                            (60 + x % 150) as u8
                        } else {
                            255
                        });
                    }
                }
            }
        }
    }
    out
}

/// Split a wide image into its left and right halves.
pub fn halves(wide: &[u8], w: usize, h: usize, ch: usize) -> (Vec<u8>, Vec<u8>) {
    let pw = w / 2;
    let (mut l, mut r) = (Vec::new(), Vec::new());
    for y in 0..h {
        l.extend_from_slice(&wide[(y * w) * ch..(y * w + pw) * ch]);
        r.extend_from_slice(&wide[(y * w + pw) * ch..(y * w + w) * ch]);
    }
    (l, r)
}
