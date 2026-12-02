//! Runtime-dispatched SIMD (NEON, AVX2, AVX-512 ...) through `pulp`.

use std::sync::LazyLock;

use pulp::{Arch, Simd, WithSimd};

static ARCH: LazyLock<Arch> = LazyLock::new(Arch::new);

/// Run `f` compiled for the best instruction set this CPU has, so plain loops inside
/// it autovectorize for that set.
#[inline(always)]
pub(crate) fn dispatch<R>(f: impl FnOnce() -> R) -> R {
    ARCH.dispatch(f)
}

struct SumAbsDiff<'a>(&'a [f32], &'a [f32]);

impl WithSimd for SumAbsDiff<'_> {
    type Output = f32;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> f32 {
        let (ah, at) = S::as_simd_f32s(self.0);
        let (bh, bt) = S::as_simd_f32s(self.1);
        let mut acc = simd.splat_f32s(0.0);
        for (&x, &y) in ah.iter().zip(bh) {
            acc = simd.add_f32s(acc, simd.abs_f32s(simd.sub_f32s(x, y)));
        }
        let tail: f32 = at.iter().zip(bt).map(|(x, y)| (x - y).abs()).sum();
        simd.reduce_sum_f32s(acc) + tail
    }
}

/// Mean of |a - b| over equally long slices.
pub(crate) fn mean_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    ARCH.dispatch(SumAbsDiff(a, b)) as f64 / a.len() as f64
}

#[cfg(test)]
mod tests {
    use super::mean_abs_diff;

    #[test]
    fn mean_abs_diff_handles_every_tail_length() {
        for n in 1..=70usize {
            let a: Vec<f32> = (0..n).map(|i| (i * 37 % 251) as f32).collect();
            let b: Vec<f32> = (0..n).map(|i| (i * 91 % 241) as f32).collect();
            let want: f64 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs() as f64)
                .sum::<f64>()
                / n as f64;
            assert!((mean_abs_diff(&a, &b) - want).abs() < 1e-9, "n={n}");
        }
    }
}
