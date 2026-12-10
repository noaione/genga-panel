//! detects the original resolution of an upscaled grayscale image.
//!
//! resampling leaves a mirror image in the 2-D DCT spectrum around the
//! coefficient index equal to the source size: coefficients `n - j` and
//! `n + j` end up with opposite signs far more often than chance. for each
//! candidate size `n` the confidence is the fraction of such pairs
//! (`j = 1..=range`, over every row or column of the spectrum) that differ in
//! sign. widths and heights are scored from the same transform.

mod bits;
mod calc;
pub mod common;
mod dct;

use std::thread;

pub use calc::{Algorithm, Magnitude, SignCounts};
pub use common::{
    BAD_CONFIDENCE, DEFAULT_RANGE, Error, MAX_COMPRESSION_FILTER, MAX_DIMENSION, MAX_PIXELS,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options<T: Algorithm = SignCounts> {
    pub method: T,
    /// neighbouring coefficients compared on each side of a candidate size.
    pub range: usize,
    /// minimum confidence, 0..=1. 0 reports every candidate. the default is
    /// the algorithm's [`Algorithm::default_threshold`].
    pub threshold: f32,
    /// keeps only candidates whose offset from `range` is a multiple of
    /// `2^compression_filter`. 0 disables it.
    pub compression_filter: u8,
    /// worker threads. 0 uses the available parallelism, 1 stays on the caller.
    pub threads: usize,
}

impl Default for Options<SignCounts> {
    fn default() -> Self {
        Self::for_method(SignCounts)
    }
}

impl<T: Algorithm + Copy> Options<T> {
    /// the defaults for `method`, including its threshold.
    pub fn for_method(method: T) -> Self {
        let threshold = method.default_threshold();
        Self {
            method,
            range: DEFAULT_RANGE,
            threshold,
            compression_filter: 0,
            threads: 0,
        }
    }
}

impl<T: Algorithm> Options<T> {
    pub fn validate(&self) -> Result<(), Error> {
        if self.range == 0 {
            return Err(Error::InvalidRange);
        }
        // NaN fails the contains check too
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(Error::InvalidThreshold(self.threshold));
        }
        if self.compression_filter > MAX_COMPRESSION_FILTER {
            return Err(Error::InvalidCompressionFilter(self.compression_filter));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Resolution {
    pub size: usize,
    /// 0..=1, or [`BAD_CONFIDENCE`] for the image's own size.
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// candidate widths, best first. the image's own width is last.
    pub widths: Vec<Resolution>,
    /// candidate heights, best first. the image's own height is last.
    pub heights: Vec<Resolution>,
}

/// runs `options.method` on a row-major grayscale image.
///
/// results with equal confidence are ordered by ascending size.
pub fn detect<T: Algorithm>(
    pixels: &[f32],
    width: usize,
    height: usize,
    options: &Options<T>,
) -> Result<Detection, Error> {
    options.validate()?;
    if width == 0 || height == 0 {
        return Err(Error::EmptyImage { width, height });
    }
    let expected = width.checked_mul(height).filter(|&n| n <= MAX_PIXELS);
    let Some(expected) = expected.filter(|_| width <= MAX_DIMENSION && height <= MAX_DIMENSION)
    else {
        return Err(Error::TooLarge { width, height });
    };
    if pixels.len() != expected {
        return Err(Error::BufferLength {
            width,
            height,
            expected,
            actual: pixels.len(),
        });
    }
    if let Some(index) = pixels.iter().position(|v| !v.is_finite()) {
        return Err(Error::NonFinite { index });
    }

    let range = options.range;
    let threads = match options.threads {
        0 => thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };
    // spawning costs more than a small image is worth
    let threads = if expected < 1 << 16 { 1 } else { threads };

    // nothing to score on either axis: skip the transform
    let candidates = |n: usize| n.saturating_sub(range.saturating_mul(2));
    let (counts_w, counts_h) = if candidates(width) == 0 && candidates(height) == 0 {
        (Vec::new(), Vec::new())
    } else {
        T::run(pixels, width, height, range, threads)?
    };

    Ok(Detection {
        widths: collect(&counts_w, width, height, options),
        heights: collect(&counts_h, height, width, options),
    })
}

/// turns inversion counts for candidates `range..size - range` into results.
fn collect<T: Algorithm>(
    counts: &[u32],
    size: usize,
    other: usize,
    options: &Options<T>,
) -> Vec<Resolution> {
    let range = options.range;
    let total = (other as f64) * (range as f64);
    let step = 1u64 << options.compression_filter;
    let mut out: Vec<Resolution> = counts
        .iter()
        .enumerate()
        .filter(|(i, _)| (*i as u64).is_multiple_of(step))
        .map(|(i, &c)| Resolution {
            size: range + i,
            confidence: (c as f64 / total) as f32,
        })
        .filter(|r| r.confidence >= options.threshold)
        .collect();
    // stable, so ties stay in ascending size order
    out.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    out.push(Resolution {
        size,
        confidence: BAD_CONFIDENCE,
    });
    out
}
