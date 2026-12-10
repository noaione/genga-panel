//! default and common shared function

use std::{sync::Mutex, thread};

/// default number of neighbouring coefficients compared on each side.
pub const DEFAULT_RANGE: usize = 12;
/// largest accepted width or height.
pub const MAX_DIMENSION: usize = 1 << 16;
/// largest accepted number of pixels.
pub const MAX_PIXELS: usize = 1 << 28;
/// largest compression filter value.
pub const MAX_COMPRESSION_FILTER: u8 = 31;
/// confidence reported for the image's own size.
pub const BAD_CONFIDENCE: f32 = -1.0;

pub type Job<'a> = Box<dyn FnOnce() -> Result<(), Error> + Send + 'a>;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("image has zero size ({width}x{height})")]
    EmptyImage { width: usize, height: usize },
    #[error(
        "image {width}x{height} exceeds the limit of {MAX_DIMENSION} per side and {MAX_PIXELS} pixels"
    )]
    TooLarge { width: usize, height: usize },
    #[error("buffer holds {actual} samples but {width}x{height} needs {expected}")]
    BufferLength {
        width: usize,
        height: usize,
        expected: usize,
        actual: usize,
    },
    #[error("sample {index} is not finite")]
    NonFinite { index: usize },
    #[error("range must be at least 1")]
    InvalidRange,
    #[error("threshold {0} is outside 0..=1")]
    InvalidThreshold(f32),
    #[error("compression filter {0} is above {MAX_COMPRESSION_FILTER}")]
    InvalidCompressionFilter(u8),
    #[error("transform failed: {0}")]
    Transform(String),
}

/// rows per job. a few jobs per thread, so a slow core (big.LITTLE) does not
/// stall the stage while the others sit idle.
pub(crate) fn per_thread(units: usize, threads: usize) -> usize {
    let jobs = if threads > 1 { threads * 4 } else { 1 };
    units.div_ceil(jobs.min(units.max(1))).max(1)
}

/// runs `jobs` on up to `threads` scoped workers that pull from a shared queue
/// (inline for one) and returns the first error.
pub(crate) fn run_jobs(jobs: Vec<Job<'_>>, threads: usize) -> Result<(), Error> {
    let workers = threads.min(jobs.len());
    if workers <= 1 {
        return jobs.into_iter().try_for_each(|job| job());
    }
    let queue = Mutex::new(jobs.into_iter());
    thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    loop {
                        // the guard is dropped before the job runs
                        let next = queue.lock().expect("queue lock").next();
                        match next {
                            Some(job) => job()?,
                            None => return Ok(()),
                        }
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .try_for_each(|h| h.join().expect("worker panicked"))
    })
}
