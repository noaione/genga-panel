//! DCT related for the actual fourier stuff to detect upsampling

use fast_transpose::{FlipMode, FlopMode, transpose_plane_f32};
use pxdct::{Pxdct, SpectralExecutor};

use crate::{
    bits::pack_signs,
    common::{Error, Job, per_thread, run_jobs},
};

/// `src` is `cols` x `rows` row-major, `dst` becomes `rows` x `cols`.
pub(crate) fn transpose_plane(src: &[f32], cols: usize, rows: usize, dst: &mut [f32]) {
    let fast = transpose_plane_f32(
        src,
        cols,
        dst,
        rows,
        cols,
        rows,
        FlipMode::NoFlip,
        FlopMode::Flop,
    );
    // the fast path refuses shapes it has no kernel for (such as one-pixel
    // strips); the plain loop is fine for those
    if fast.is_err() {
        for (y, row) in src.chunks_exact(cols).enumerate() {
            for (x, &v) in row.iter().enumerate() {
                dst[x * rows + y] = v;
            }
        }
    }
}

fn scratch_for(exec: &SpectralExecutor<f32>) -> Vec<f32> {
    vec![0.0; exec.scratch_size()]
}

/// sum in 16 independent lanes so it vectorises. only the mean's accuracy
/// matters here, not its exact value.
fn lane_sum(row: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (chunks, tail) = row.as_chunks::<16>();
    for c in chunks {
        for i in 0..16 {
            acc[i] += c[i];
        }
    }
    acc.iter().sum::<f32>() + tail.iter().sum::<f32>()
}

pub(crate) fn make_executor(len: usize) -> Result<SpectralExecutor<f32>, Error> {
    Pxdct::make_dct2_f32(len).map_err(|e| Error::Transform(e.to_string()))
}

pub(crate) fn dct_row(
    exec: &SpectralExecutor<f32>,
    row: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), Error> {
    exec.execute_with_scratch(row, scratch)
        .map_err(|e| Error::Transform(e.to_string()))
}

/// dct-II of every row of `src` (rows of `len`) into `data`, with the row mean
/// taken out first. the mean only feeds coefficient 0, and leaving it in costs the other
/// coefficients rounding noise in proportion to the image's brightness, which
/// decides the sign of the near-zero coefficients past the source size.
pub(crate) fn dct_rows_centered(
    src: &[f32],
    data: &mut [f32],
    len: usize,
    exec: &SpectralExecutor<f32>,
    threads: usize,
) -> Result<(), Error> {
    let per = per_thread(data.len() / len, threads);
    let jobs = data
        .chunks_mut(per * len)
        .zip(src.chunks(per * len))
        .map(|(piece, input)| -> Job<'_> {
            Box::new(move || {
                let mut scratch = scratch_for(exec);
                for (row, from) in piece.chunks_exact_mut(len).zip(input.chunks_exact(len)) {
                    let sum = lane_sum(from);
                    let mean = sum / len as f32;
                    for (v, &x) in row.iter_mut().zip(from) {
                        *v = x - mean;
                    }
                    dct_row(exec, row, &mut scratch)?;
                    // coefficient 0 is the row sum (any positive scale will do:
                    // only its sign against other rows matters)
                    row[0] = sum;
                }
                Ok(())
            })
        })
        .collect();
    run_jobs(jobs, threads)
}

/// dct-II of every row of `data` (rows of `len`), in place.
pub(crate) fn dct_rows(
    data: &mut [f32],
    len: usize,
    exec: &SpectralExecutor<f32>,
    threads: usize,
) -> Result<(), Error> {
    let per = per_thread(data.len() / len, threads);
    let jobs = data
        .chunks_mut(per * len)
        .map(|piece| -> Job<'_> {
            Box::new(move || {
                let mut scratch = scratch_for(exec);
                for row in piece.chunks_exact_mut(len) {
                    dct_row(exec, row, &mut scratch)?;
                }
                Ok(())
            })
        })
        .collect();
    run_jobs(jobs, threads)
}

/// dct-II of every row of `data` (rows of `len`), then the signs of each row
/// into the matching `words`-wide rows of `pos` and `neg`, while the row is
/// still in cache.
pub(crate) fn dct_rows_signs(
    data: &mut [f32],
    len: usize,
    exec: &SpectralExecutor<f32>,
    pos: &mut [u64],
    neg: &mut [u64],
    words: usize,
    threads: usize,
) -> Result<(), Error> {
    let per = per_thread(data.len() / len, threads);
    let jobs = data
        .chunks_mut(per * len)
        .zip(pos.chunks_mut(per * words))
        .zip(neg.chunks_mut(per * words))
        .map(|((piece, pos), neg)| -> Job<'_> {
            Box::new(move || {
                let mut scratch = scratch_for(exec);
                let planes = pos.chunks_exact_mut(words).zip(neg.chunks_exact_mut(words));
                for (row, (p, n)) in piece.chunks_exact_mut(len).zip(planes) {
                    dct_row(exec, row, &mut scratch)?;
                    pack_signs(row, p, n);
                }
                Ok(())
            })
        })
        .collect();
    run_jobs(jobs, threads)
}
