//! scipy.ndimage.gaussian_filter1d(mode="mirror", truncate=4.0) on a single float32 line.

use crate::simd;

fn kernel(sigma: f64) -> Vec<f64> {
    let radius = (4.0 * sigma + 0.5) as i64;
    let s2 = sigma * sigma;
    let mut w: Vec<f64> = (-radius..=radius)
        .map(|x| (-0.5 / s2 * (x * x) as f64).exp())
        .collect();
    let sum: f64 = w.iter().sum();
    for v in &mut w {
        *v /= sum;
    }
    w
}

/// Reflect-101 index (d c b | a b c d | c b a).
#[inline]
fn mirror(i: i64, n: i64) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut m = i.rem_euclid(period);
    if m >= n {
        m = period - m;
    }
    m as usize
}

pub(crate) struct Gaussian {
    w: Vec<f64>,
}

impl Gaussian {
    pub(crate) fn new(sigma: f64) -> Self {
        Self { w: kernel(sigma) }
    }

    pub(crate) fn blur(&self, line: &[f32], out: &mut [f32]) {
        let r = self.w.len() / 2;
        let n = line.len() as i64;
        // the line with `r` mirrored samples on each side, so every output reads a plain window
        let ext: Vec<f64> = (-(r as i64)..n + r as i64)
            .map(|i| line[mirror(i, n)] as f64)
            .collect();
        let w = &self.w;
        // taps outermost, outputs innermost: every output keeps its serial summation order,
        // and the inner loop is a plain element-wise pass the compiler can vectorize
        let mut acc: Vec<f64> = ext[r..r + out.len()].iter().map(|&c| c * w[r]).collect();
        simd::dispatch(|| {
            for j in 1..=r {
                let (lo, hi) = (&ext[r - j..], &ext[r + j..]);
                let wj = w[r + j];
                for (i, a) in acc.iter_mut().enumerate() {
                    *a += (lo[i] + hi[i]) * wj;
                }
            }
        });
        for (o, a) in out.iter_mut().zip(&acc) {
            *o = *a as f32;
        }
    }
}
