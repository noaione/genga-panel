//! `cargo bench -p mangaspreads` (filter: `cargo bench -p mangaspreads -- features`).

#[path = "../tests/common/mod.rs"]
mod common;

use std::hint::black_box;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use mangaspreads::*;

const W: usize = 1400;
const H: usize = 2000;

fn channels(ch: usize) -> Channels {
    match ch {
        1 => Channels::Gray,
        3 => Channels::Rgb,
        _ => Channels::Rgba,
    }
}

fn features(c: &mut Criterion) {
    let mut g = c.benchmark_group("edge_features");
    for (name, ch) in [("gray", 1), ("rgb", 3), ("rgba", 4)] {
        let px = common::scene(7, W, H, ch);
        let img = PageImage::new(W as u32, H as u32, channels(ch), &px).unwrap();
        g.throughput(Throughput::Bytes(px.len() as u64));
        g.bench_function(name, |b| b.iter(|| edge_features(black_box(&img))));
    }
    g.finish();
}

/// A folder of `n` pages whose pair (n/2, n/2+1) is a real spread.
fn folder(n: u64) -> Vec<EdgeFeatures> {
    let (w, h) = (700usize, 1000usize);
    let spread = n / 2;
    let wide = common::scene(900, 2 * w, h, 1);
    let (l, r) = common::halves(&wide, 2 * w, h, 1);
    (1..=n)
        .map(|k| {
            let px = match k {
                k if k == spread => l.clone(),
                k if k == spread + 1 => r.clone(),
                k => common::scene(100 + k, w, h, 1),
            };
            edge_features(&PageImage::new(w as u32, h as u32, Channels::Gray, &px).unwrap())
        })
        .collect()
}

fn scoring(c: &mut Criterion) {
    let feats = folder(40);
    let params = DetectionParams::default();
    let (lf, rf) = (&feats[19], &feats[20]);

    let mut g = c.benchmark_group("score");
    g.bench_function("score_features", |b| {
        b.iter(|| score_features(black_box(lf), black_box(rf), &params))
    });
    g.bench_function("smooth_band", |b| {
        b.iter(|| smooth_band(black_box(&lf.right)))
    });

    let sm: Vec<(Band, Band)> = feats
        .iter()
        .map(|f| (smooth_band(&f.left), smooth_band(&f.right)))
        .collect();
    let pl: Vec<&Band> = sm
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 19 && *i != 20)
        .map(|(_, p)| &p.0)
        .collect();
    let pr: Vec<&Band> = sm
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 19 && *i != 20)
        .map(|(_, p)| &p.1)
        .collect();
    g.bench_function("apply_distinctiveness_pool38", |b| {
        b.iter_batched(
            || score_features(lf, rf, &params),
            |mut sc| apply_distinctiveness(&mut sc, lf, rf, &pl, &pr, &params),
            BatchSize::SmallInput,
        )
    });
    g.finish();
}

fn detect(c: &mut Criterion) {
    let feats = folder(40);
    let entries: Vec<PageFeatures> = feats
        .into_iter()
        .enumerate()
        .map(|(i, f)| PageFeatures {
            number: i as u64 + 1,
            features: Some(f),
        })
        .collect();
    let opts = DetectOptions::default();
    c.bench_function("detect_from_features_40_pages", |b| {
        b.iter(|| detect_from_features(black_box(&entries), &opts).unwrap())
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(20);
    targets = features, scoring, detect
}
criterion_main!(benches);
