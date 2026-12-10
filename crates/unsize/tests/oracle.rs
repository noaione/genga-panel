//! compares against numbers taken from the reference tool (see `oracle_data.rs`
//! for how each row was produced). the images are generated here, so nothing
//! outside the repository is needed.
mod common;
mod oracle_data;

use std::collections::HashMap;
use unsize::{Algorithm, BAD_CONFIDENCE, Magnitude, Options, Resolution, SignCounts, detect};

fn parse(line: &str) -> HashMap<usize, f32> {
    line.split_whitespace()
        .map(|t| {
            let (s, c) = t.split_once(':').unwrap();
            (s.parse().unwrap(), c.parse().unwrap())
        })
        .collect()
}

fn options<T: Algorithm + Copy>(method: T, args: &str) -> Options<T> {
    let mut o = Options::for_method(method);
    let mut it = args.split_whitespace();
    while let Some(flag) = it.next() {
        match flag {
            "-v3" => {}
            "-x" => o.threshold = it.next().unwrap().parse::<f32>().unwrap() / 100.0,
            "-r" => o.range = it.next().unwrap().parse().unwrap(),
            "-f" => o.compression_filter = it.next().unwrap().parse().unwrap(),
            other => panic!("unknown flag {other}"),
        }
    }
    o
}

fn check(what: &str, got: &[Resolution], want: &HashMap<usize, f32>, tolerance: f32) {
    let got_map: HashMap<usize, f32> = got.iter().map(|r| (r.size, r.confidence)).collect();
    let mut a: Vec<_> = got_map.keys().collect();
    let mut b: Vec<_> = want.keys().collect();
    a.sort();
    b.sort();
    assert_eq!(a, b, "{what}: sizes differ");
    for (size, c) in want {
        // six printed digits in the reference output
        assert!(
            (got_map[size] - c).abs() <= tolerance,
            "{what}: size {size} has {} but the reference has {c}",
            got_map[size]
        );
    }
    assert!(
        got.windows(2).all(|w| w[0].confidence >= w[1].confidence),
        "{what}: not sorted by confidence"
    );
    assert_eq!(got.last().unwrap().confidence, BAD_CONFIDENCE, "{what}");
}

fn compare<T: Algorithm + Copy>(method: T, data: &[(&str, &str, &str, &str)], tolerance: f32) {
    let cases = common::cases();
    for (name, args, widths, heights) in data {
        let c = cases.iter().find(|c| c.name == *name).unwrap();
        let d = detect(&c.pixels, c.width, c.height, &options(method, args)).unwrap();
        check(
            &format!("{name} {args} widths"),
            &d.widths,
            &parse(widths),
            tolerance,
        );
        check(
            &format!("{name} {args} heights"),
            &d.heights,
            &parse(heights),
            tolerance,
        );
    }
}

#[test]
fn matches_reference_outputs() {
    compare(SignCounts, oracle_data::DATA, 1e-4);
}

#[test]
fn magnitude_matches_reference_outputs() {
    compare(Magnitude, oracle_data::MAG_DATA, 1e-3);
}

#[test]
fn threads_do_not_change_results() {
    // above the size where worker threads are used
    let (w, h) = (300, 250);
    let px = common::resize(
        &common::page(200, 170, 5),
        200,
        170,
        w,
        h,
        common::Kernel::Bicubic,
    );
    let run = |threads| {
        let o = Options {
            threads,
            threshold: 0.0,
            ..Options::default()
        };
        detect(&px, w, h, &o).unwrap()
    };
    let one = run(1);
    assert_eq!(one, run(4));
    assert_eq!(one, run(0));
    assert_eq!(one.widths[0].size, 200);
    assert_eq!(one.heights[0].size, 170);

    let run_mag = |threads| {
        let mut o = Options::for_method(Magnitude);
        o.threads = threads;
        o.threshold = 0.0;
        detect(&px, w, h, &o).unwrap()
    };
    let one = run_mag(1);
    assert_eq!(one, run_mag(4));
    assert_eq!(one, run_mag(0));
    assert_eq!(one.widths[0].size, 200);
}
