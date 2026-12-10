//! timing on generated pages: cargo run --release -p unsize --example time
use std::time::Instant;
use unsize::{Options, detect};

fn page(w: usize, h: usize) -> Vec<f32> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    (0..w * h)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}

fn main() {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!("available parallelism: {threads}");
    for (w, h) in [(1600, 2400), (1601, 2399), (1200, 1700)] {
        let px = page(w, h);
        for (label, t) in [("1 thread", 1), ("threaded", 0)] {
            let opts = Options {
                threads: t,
                ..Options::default()
            };
            detect(&px, w, h, &opts).unwrap();
            let mut times: Vec<f64> = (0..20)
                .map(|_| {
                    let t0 = Instant::now();
                    std::hint::black_box(detect(&px, w, h, &opts).unwrap());
                    t0.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            println!(
                "{w}x{h} {label}: median {:.2} ms, best {:.2} ms",
                times[10], times[0]
            );
        }
    }
}
