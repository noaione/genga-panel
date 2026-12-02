//! SIMD kernels for the spread detector.

// Inline the same loop in both versions so LLVM can vectorize it for AVX2
// without making the rest of the x86-64 build require AVX2.
macro_rules! dispatch_kernel {
    (fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn kernel($($arg: $ty),*) $(-> $ret)? $body

            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $ty),*) $(-> $ret)? {
                    kernel($($arg),*)
                }

                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the runtime check includes OS support for the AVX registers.
                    return unsafe { avx2($($arg),*) };
                }
            }
            kernel($($arg),*)
        }
    };
}
pub(crate) use dispatch_kernel;

#[inline]
fn sum_abs_diff_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
fn sum_abs_diff_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::{vabdq_f32, vaddq_f32, vdupq_n_f32, vgetq_lane_f32, vld1q_f32};

    let (a, a_tail) = a.as_chunks::<4>();
    let (b, b_tail) = b.as_chunks::<4>();
    let mut acc = vdupq_n_f32(0.0);
    for (a, b) in a.iter().zip(b) {
        // SAFETY: both arrays hold four initialized floats. vld1q accepts unaligned loads.
        let (a, b) = unsafe { (vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr())) };
        acc = vaddq_f32(acc, vabdq_f32(a, b));
    }
    // Keep the previous summation order so rounding preserves trim/shift tie breaks.
    let sum = (vgetq_lane_f32::<0>(acc) + vgetq_lane_f32::<2>(acc))
        + (vgetq_lane_f32::<1>(acc) + vgetq_lane_f32::<3>(acc));
    sum + sum_abs_diff_scalar(a_tail, b_tail)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sum_abs_diff_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_andnot_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps, _mm256_sub_ps,
    };

    let (a, a_tail) = a.as_chunks::<8>();
    let (b, b_tail) = b.as_chunks::<8>();
    let sign = _mm256_set1_ps(-0.0);
    let mut acc = _mm256_setzero_ps();
    for (a, b) in a.iter().zip(b) {
        // SAFETY: both arrays hold eight initialized floats. loadu accepts unaligned loads.
        let (a, b) = unsafe { (_mm256_loadu_ps(a.as_ptr()), _mm256_loadu_ps(b.as_ptr())) };
        acc = _mm256_add_ps(acc, _mm256_andnot_ps(sign, _mm256_sub_ps(a, b)));
    }
    let mut lanes = [0.0; 8];
    // SAFETY: lanes has room for all eight floats and storeu accepts unaligned stores.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    let [a, b, c, d, e, f, g, h] = lanes;
    let sum = ((a + e) + (c + g)) + ((b + f) + (d + h));
    sum + sum_abs_diff_scalar(a_tail, b_tail)
}

fn sum_abs_diff_dispatched(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check includes OS support for the AVX registers.
        return unsafe { sum_abs_diff_avx2(a, b) };
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let sum = {
        // SAFETY: NEON is enabled for this build.
        unsafe { sum_abs_diff_neon(a, b) }
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let sum = sum_abs_diff_scalar(a, b);
    sum
}

/// Mean of |a - b| over equally long slices.
pub(crate) fn mean_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    f64::from(sum_abs_diff_dispatched(a, b)) / a.len() as f64
}

#[cfg(test)]
mod tests {
    use super::{mean_abs_diff, sum_abs_diff_dispatched};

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

    #[test]
    fn fractional_differences_keep_the_previous_summation_order() {
        let base = 128.0_f32;
        let half_ulp = (base.next_up() - base) * 0.5;
        let a = [
            base, half_ulp, half_ulp, half_ulp, half_ulp, 0.0, 0.0, 0.0, half_ulp,
        ];

        #[cfg(target_arch = "x86_64")]
        let vectorized = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let vectorized = cfg!(all(target_arch = "aarch64", target_feature = "neon"));
        let expected = if vectorized {
            base.next_up().next_up()
        } else {
            base
        };
        assert_eq!(sum_abs_diff_dispatched(&a, &[0.0; 9]), expected);
    }
}
