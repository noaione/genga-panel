mod common;

use unsize::{
    Algorithm, BAD_CONFIDENCE, DEFAULT_RANGE, Detection, Error, MAX_DIMENSION, Magnitude, Options,
    SignCounts, detect,
};

fn all(threshold: f32) -> Options {
    Options {
        threshold,
        ..Options::default()
    }
}

fn run<T: Algorithm>(px: &[f32], w: usize, h: usize, o: &Options<T>) -> Detection {
    detect(px, w, h, o).unwrap()
}

#[test]
fn defaults() {
    let o = Options::default();
    assert_eq!(
        (o.range, o.threshold, o.compression_filter),
        (DEFAULT_RANGE, 0.55, 0)
    );
    assert_eq!(DEFAULT_RANGE, 12);
}

#[test]
fn rejects_bad_input() {
    let px = vec![0.5f32; 16];
    let o = Options::default();
    assert_eq!(
        detect(&px, 0, 4, &o),
        Err(Error::EmptyImage {
            width: 0,
            height: 4
        })
    );
    assert_eq!(
        detect(&px, 4, 0, &o),
        Err(Error::EmptyImage {
            width: 4,
            height: 0
        })
    );
    assert_eq!(
        detect(&px, 5, 4, &o),
        Err(Error::BufferLength {
            width: 5,
            height: 4,
            expected: 20,
            actual: 16
        })
    );
    assert_eq!(
        detect(&px, MAX_DIMENSION + 1, 1, &o),
        Err(Error::TooLarge {
            width: MAX_DIMENSION + 1,
            height: 1
        })
    );
    assert_eq!(
        detect(&px, usize::MAX, 2, &o),
        Err(Error::TooLarge {
            width: usize::MAX,
            height: 2
        })
    );
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut p = px.clone();
        p[7] = bad;
        assert_eq!(detect(&p, 4, 4, &o), Err(Error::NonFinite { index: 7 }));
    }
}

#[test]
fn rejects_bad_options() {
    let px = vec![0.5f32; 16];
    let bad = |o: Options| detect(&px, 4, 4, &o).unwrap_err();
    assert_eq!(
        bad(Options {
            range: 0,
            ..Options::default()
        }),
        Error::InvalidRange
    );
    for t in [f32::NAN, -0.01, 1.01, f32::INFINITY] {
        assert!(matches!(bad(all(t)), Error::InvalidThreshold(_)), "{t}");
    }
    assert_eq!(
        bad(Options {
            compression_filter: 32,
            ..Options::default()
        }),
        Error::InvalidCompressionFilter(32)
    );
    // the edges are fine
    for t in [0.0, 1.0] {
        assert!(detect(&px, 4, 4, &all(t)).is_ok());
    }
    let f = Options {
        compression_filter: 31,
        ..Options::default()
    };
    assert!(detect(&px, 4, 4, &f).is_ok());
}

#[test]
fn threshold_zero_lists_every_candidate() {
    let (w, h) = (100, 80);
    let px = common::page(w, h, 3);
    let d = run(&px, w, h, &all(0.0));
    // candidates are range..size - range, plus the image's own size
    assert_eq!(d.widths.len(), w - 24 + 1);
    assert_eq!(d.heights.len(), h - 24 + 1);
    let mut sizes: Vec<_> = d.widths.iter().map(|r| r.size).collect();
    sizes.sort();
    assert_eq!(sizes[0], 12);
    assert_eq!(sizes[sizes.len() - 2], w - 13);
    assert_eq!(sizes[sizes.len() - 1], w);
    assert_eq!(d.widths.last().unwrap().confidence, BAD_CONFIDENCE);
}

#[test]
fn threshold_is_inclusive() {
    let (w, h) = (100, 80);
    let px = common::page(w, h, 3);
    let d = run(&px, w, h, &all(0.0));
    let pick = d.widths[10];
    let at = run(&px, w, h, &all(pick.confidence));
    assert!(at.widths.contains(&pick));
    // everything above is in, everything below is out
    for r in &d.widths[..d.widths.len() - 1] {
        assert_eq!(at.widths.contains(r), r.confidence >= pick.confidence);
    }
    let above = run(
        &px,
        w,
        h,
        &all(f32::from_bits(pick.confidence.to_bits() + 1)),
    );
    assert!(!above.widths.contains(&pick));
}

#[test]
fn threshold_one_keeps_only_certain_results() {
    let px = common::page(60, 60, 4);
    let d = run(&px, 60, 60, &all(1.0));
    assert!(
        d.widths
            .iter()
            .all(|r| r.confidence == 1.0 || r.confidence == BAD_CONFIDENCE)
    );
}

#[test]
fn compression_filter_keeps_every_nth_candidate() {
    let (w, h) = (100, 80);
    let px = common::page(w, h, 3);
    for f in 1..=5u8 {
        let o = Options {
            compression_filter: f,
            ..all(0.0)
        };
        let d = run(&px, w, h, &o);
        let step = 1usize << f;
        let kept: Vec<usize> = d
            .widths
            .iter()
            .map(|r| r.size)
            .filter(|&s| s != w)
            .collect();
        assert!(kept.iter().all(|s| (s - 12) % step == 0), "filter {f}");
        assert_eq!(kept.len(), (w - 24).div_ceil(step), "filter {f}");
        assert_eq!(d.widths.last().unwrap().size, w);
    }
    // 2^31 leaves only the first candidate
    let d = run(
        &px,
        w,
        h,
        &Options {
            compression_filter: 31,
            ..all(0.0)
        },
    );
    assert_eq!(d.widths.iter().map(|r| r.size).collect::<Vec<_>>().len(), 2);
}

#[test]
fn tiny_and_degenerate_shapes() {
    let o = all(0.0);
    // too small for any candidate: only the given sizes come back
    for (w, h) in [(1, 1), (2, 2), (13, 13), (24, 24)] {
        let d = run(&common::page(w, h, 1), w, h, &o);
        assert_eq!(
            d.widths,
            [unsize::Resolution {
                size: w,
                confidence: BAD_CONFIDENCE
            }]
        );
        assert_eq!(
            d.heights,
            [unsize::Resolution {
                size: h,
                confidence: BAD_CONFIDENCE
            }]
        );
    }
    // one candidate
    let d = run(&common::page(25, 25, 1), 25, 25, &o);
    assert_eq!(d.widths.len(), 2);
    assert_eq!(d.widths[0].size, 12);
    // a range wider than the image
    let wide = Options { range: 1000, ..o };
    let d = run(&common::page(50, 50, 1), 50, 50, &wide);
    assert_eq!(d.widths.len(), 1);
    // one pixel wide: nothing to score across, 12 pairs down each column
    let d = run(&common::page(1, 40, 1), 1, 40, &o);
    assert_eq!(d.widths.len(), 1);
    assert_eq!(d.heights.len(), 40 - 24 + 1);
    assert!(
        d.heights
            .iter()
            .all(|r| (r.confidence * 12.0).fract().abs() < 1e-4 || r.confidence < 0.0)
    );
}

#[test]
fn flat_and_scaled_images() {
    let o = all(0.0);
    let zero = run(&vec![0.0; 40 * 40], 40, 40, &o);
    assert!(
        zero.widths[..zero.widths.len() - 1]
            .iter()
            .all(|r| r.confidence == 0.0)
    );
    // only signs matter, so the brightness scale does not
    let px = common::page(60, 50, 8);
    let tiny: Vec<f32> = px.iter().map(|v| v * 1e-30).collect();
    let big: Vec<f32> = px.iter().map(|v| v * 1e20).collect();
    let base = run(&px, 60, 50, &o);
    for scaled in [tiny, big] {
        let d = run(&scaled, 60, 50, &o);
        assert_eq!(d.widths.len(), base.widths.len());
        for (a, b) in d.widths.iter().zip(&base.widths) {
            assert!((a.confidence - b.confidence).abs() < 1e-3);
        }
    }
}

#[test]
fn finds_the_source_size() {
    let src = common::page(72, 90, 2);
    for kernel in [common::Kernel::Bilinear, common::Kernel::Bicubic] {
        let big = common::resize(&src, 72, 90, 130, 160, kernel);
        let d = run(&big, 130, 160, &Options::default());
        assert_eq!(d.widths[0].size, 72);
        assert_eq!(d.heights[0].size, 90);
        assert!(d.widths[0].confidence > 0.9);
    }
}

#[test]
fn ties_come_back_in_ascending_size() {
    let d = run(&common::page(1, 40, 1), 1, 40, &all(0.0));
    for w in d.heights.windows(2) {
        if w[0].confidence == w[1].confidence {
            assert!(w[0].size < w[1].size);
        }
    }
}

#[test]
fn methods_have_names_and_thresholds() {
    assert_eq!(SignCounts::NAME, "sign");
    assert_eq!(Magnitude::NAME, "magnitude");
    assert_eq!(
        Options::for_method(SignCounts).threshold,
        SignCounts.default_threshold()
    );
    assert_eq!(
        Options::for_method(Magnitude).threshold,
        Magnitude.default_threshold()
    );
    assert_eq!(Options::for_method(Magnitude).threshold, 0.40);
    assert_eq!(Options::default(), Options::for_method(SignCounts));
}

#[test]
fn magnitude_finds_the_source_size() {
    let src = common::page(72, 90, 2);
    let kernels = [common::Kernel::Bilinear, common::Kernel::Bicubic];
    for (i, kernel) in kernels.into_iter().enumerate() {
        let big = common::resize(&src, 72, 90, 130, 160, kernel);
        let d = run(&big, 130, 160, &Options::for_method(Magnitude));
        assert_eq!(d.widths[0].size, 72, "kernel {i}");
        assert_eq!(d.heights[0].size, 90, "kernel {i}");
        assert!(d.widths[0].confidence > 0.7, "kernel {i}");
        assert!(d.heights[0].confidence > 0.7, "kernel {i}");
    }
}
