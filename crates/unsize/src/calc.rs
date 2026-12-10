use crate::{
    bits::{count_inversions, transpose_bits, words_for},
    common::{Error, Job, per_thread, run_jobs},
    dct::{dct_rows, dct_rows_centered, dct_rows_signs, make_executor, transpose_plane},
};

pub trait Algorithm {
    const NAME: &str;

    fn default_threshold(self) -> f32;

    fn run(
        pixels: &[f32],
        width: usize,
        height: usize,
        range: usize,
        threads: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), Error>;
}

/// transposes `src` (rows of `width`) into `dst` (rows of `height`), with a
/// band of output rows per job.
fn transpose_bands(
    src: &[f32],
    dst: &mut [f32],
    width: usize,
    height: usize,
    threads: usize,
) -> Result<(), Error> {
    // columns become rows: dst[x * height + y]. each thread takes a band of
    // output rows, which is a band of input columns. the transpose wants an
    // exactly sized input, so the band is copied out first.
    let per = per_thread(width, threads);
    let jobs = dst
        .chunks_mut(per * height)
        .enumerate()
        .map(|(i, piece)| -> Job<'_> {
            Box::new(move || {
                let (x0, cols) = (i * per, piece.len() / height);
                let mut strip = Vec::with_capacity(cols * height);
                for row in src.chunks_exact(width) {
                    strip.extend_from_slice(&row[x0..x0 + cols]);
                }
                transpose_plane(&strip, cols, height, piece);
                Ok(())
            })
        })
        .collect();
    run_jobs(jobs, threads)
}

/// counts coefficients on either side of the candidate with opposite signs.
/// inversion counts per candidate for widths and heights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignCounts;

impl SignCounts {
    /// 2-D DCT-II sign planes of the image: `width` rows of `height` bits.
    fn planes(
        pixels: &[f32],
        width: usize,
        height: usize,
        threads: usize,
    ) -> Result<(Vec<u64>, Vec<u64>), Error> {
        let exec_w = make_executor(width)?;
        let exec_h = make_executor(height)?;

        // rows of `width`, transformed along x
        // zeroed lazily, so the pages are first touched by the worker threads
        let mut a = vec![0.0f32; pixels.len()];
        dct_rows_centered(pixels, &mut a, width, &exec_w, threads)?;

        let mut b = vec![0.0f32; a.len()];
        transpose_bands(&a, &mut b, width, height, threads)?;

        // transform along y, then keep only the signs
        let words = words_for(height);
        let mut pos = vec![0u64; width * words];
        let mut neg = vec![0u64; width * words];
        dct_rows_signs(&mut b, height, &exec_h, &mut pos, &mut neg, words, threads)?;
        Ok((pos, neg))
    }

    /// counts inversions for candidates `range..rows - range` over sign planes
    /// of `rows` rows of `words` words.
    fn analyse(
        pos: &[u64],
        neg: &[u64],
        rows: usize,
        words: usize,
        range: usize,
        threads: usize,
    ) -> Vec<u32> {
        let n = rows.saturating_sub(range.saturating_mul(2));
        let mut counts = vec![0u32; n];
        if n == 0 {
            return counts;
        }
        fn row(plane: &[u64], r: usize, words: usize) -> &[u64] {
            &plane[r * words..(r + 1) * words]
        }
        let fill = |first: usize, piece: &mut [u32]| {
            for (i, slot) in piece.iter_mut().enumerate() {
                let c = range + first + i;
                *slot = (1..=range)
                    .map(|j| {
                        let (lo, hi) = (c - j, c + j);
                        count_inversions(
                            row(pos, lo, words),
                            row(neg, lo, words),
                            row(pos, hi, words),
                            row(neg, hi, words),
                        )
                    })
                    .sum();
            }
        };
        // the work is a few hundred thousand word operations on a page: only
        // worth threads for much bigger planes
        let threads = if n * range * words < 1 << 20 {
            1
        } else {
            threads
        };
        let per = per_thread(n, threads);
        let fill = &fill;
        let jobs = counts
            .chunks_mut(per)
            .enumerate()
            .map(|(i, piece)| -> Job<'_> {
                Box::new(move || {
                    fill(i * per, piece);
                    Ok(())
                })
            })
            .collect();
        run_jobs(jobs, threads).expect("analysis cannot fail");
        counts
    }
}

impl Algorithm for SignCounts {
    const NAME: &str = "sign";

    fn default_threshold(self) -> f32 {
        0.55
    }

    fn run(
        pixels: &[f32],
        width: usize,
        height: usize,
        range: usize,
        threads: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), Error> {
        let (pos, neg) = SignCounts::planes(pixels, width, height, threads)?;
        // the signs of the same coefficients seen the other way round
        let pos_t = transpose_bits(&pos, width, height);
        let neg_t = transpose_bits(&neg, width, height);
        let widths = SignCounts::analyse(&pos, &neg, width, words_for(height), range, threads);
        let heights = SignCounts::analyse(&pos_t, &neg_t, height, words_for(width), range, threads);

        Ok((widths, heights))
    }
}

/// counts coefficients on either side of the candidate whose signs differ and
/// whose magnitudes are similar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Magnitude;

impl Magnitude {
    /// 2-D DCT-II of the image: `width` rows of `height` coefficients.
    fn spectrum(
        pixels: &[f32],
        width: usize,
        height: usize,
        threads: usize,
    ) -> Result<Vec<f32>, Error> {
        let exec_w = make_executor(width)?;
        let exec_h = make_executor(height)?;
        let mut a = vec![0.0f32; pixels.len()];
        dct_rows_centered(pixels, &mut a, width, &exec_w, threads)?;
        let mut b = vec![0.0f32; a.len()];
        transpose_bands(&a, &mut b, width, height, threads)?;
        dct_rows(&mut b, height, &exec_h, threads)?;
        Ok(b)
    }

    /// whether the pair has inverted signs and similar magnitudes, i.e.
    /// `-2 < lo / hi < 0`.
    fn inverted(lo: f32, hi: f32) -> bool {
        // the denominator keeps the sign, so an inverted pair makes the ratio
        // negative. the epsilon keeps a zero from swallowing the pair.
        let hi = hi.abs().max(f32::EPSILON).copysign(hi);
        (lo / hi + 1.0).abs() < 1.0
    }

    /// counts matches for candidates `range..rows - range` over a spectrum of
    /// `rows` rows of `cols` coefficients.
    fn analyse(
        spectrum: &[f32],
        rows: usize,
        cols: usize,
        range: usize,
        threads: usize,
    ) -> Vec<u32> {
        let n = rows.saturating_sub(range.saturating_mul(2));
        let mut counts = vec![0u32; n];
        if n == 0 {
            return counts;
        }
        fn row(spectrum: &[f32], r: usize, cols: usize) -> &[f32] {
            &spectrum[r * cols..(r + 1) * cols]
        }
        let fill = |first: usize, piece: &mut [u32]| {
            for (i, slot) in piece.iter_mut().enumerate() {
                let c = range + first + i;
                let mut total = 0u32;
                for j in 1..=range {
                    let lo = row(spectrum, c - j, cols);
                    let hi = row(spectrum, c + j, cols);
                    for (&l, &h) in lo.iter().zip(hi) {
                        total += u32::from(Magnitude::inverted(l, h));
                    }
                }
                *slot = total;
            }
        };
        // like the sign analysis, only worth threads for much bigger planes
        let threads = if n * range * cols < 1 << 20 {
            1
        } else {
            threads
        };
        let per = per_thread(n, threads);
        let fill = &fill;
        let jobs = counts
            .chunks_mut(per)
            .enumerate()
            .map(|(i, piece)| -> Job<'_> {
                Box::new(move || {
                    fill(i * per, piece);
                    Ok(())
                })
            })
            .collect();
        run_jobs(jobs, threads).expect("analysis cannot fail");
        counts
    }
}

impl Algorithm for Magnitude {
    const NAME: &str = "magnitude";

    fn default_threshold(self) -> f32 {
        0.40
    }

    fn run(
        pixels: &[f32],
        width: usize,
        height: usize,
        range: usize,
        threads: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), Error> {
        let spectrum = Magnitude::spectrum(pixels, width, height, threads)?;
        let widths = Magnitude::analyse(&spectrum, width, height, range, threads);
        // the same coefficients seen the other way round
        let mut transposed = vec![0.0f32; spectrum.len()];
        transpose_plane(&spectrum, height, width, &mut transposed);
        let heights = Magnitude::analyse(&transposed, height, width, range, threads);
        Ok((widths, heights))
    }
}
